"""Use a shared Python trainer with independent Unity Players."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from mlagents.trainers.env_manager import EnvManager, EnvironmentStep
from mlagents.trainers.settings import ParameterRandomizationSettings
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfig, EngineConfigurationChannel
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel


@dataclass
class Player:
    index: int
    env: object
    parameters: EnvironmentParametersChannel
    stats: StatsSideChannel
    previous: EnvironmentStep
    pending: dict = field(default_factory=dict)

    def exchange(self, actions, parameters, reset=False):
        for name, value in parameters.items():
            if isinstance(value, ParameterRandomizationSettings):
                value.apply(name, self.parameters)
            else:
                self.parameters.set_float_parameter(name, float(value))
        if reset:
            self.env.reset()
        else:
            for name, action in actions.items():
                if len(action.agent_ids):
                    self.env.set_actions(name, action.env_action)
            self.env.step()
        observations = {name: self.env.get_steps(name) for name in self.env.behavior_specs}
        return EnvironmentStep(observations, self.index, actions, self.stats.get_and_reset_stats())


class ThreadedRecoverEnvManager(EnvManager):
    def __init__(self, factory, options, n_env):
        super().__init__()
        if options.env_settings.env_path is None:
            raise ValueError("Threaded Recover environments require a standalone Player")
        self.pool = ThreadPoolExecutor(max_workers=n_env, thread_name_prefix="recover-player")
        self.players = []
        self.inflight = {}
        self.specs = {}
        settings = options.engine_settings
        engine_config = EngineConfig(width=settings.width, height=settings.height,
                                     quality_level=settings.quality_level, time_scale=settings.time_scale,
                                     target_frame_rate=settings.target_frame_rate,
                                     capture_frame_rate=settings.capture_frame_rate)

        def launch(index):
            parameters = EnvironmentParametersChannel()
            stats = StatsSideChannel()
            engine = EngineConfigurationChannel()
            engine.set_configuration(engine_config)
            env = factory(index, [parameters, engine, stats])
            return Player(index, env, parameters, stats, EnvironmentStep.empty(index))

        launches = [self.pool.submit(launch, index) for index in range(n_env)]
        try:
            self.players = [future.result() for future in launches]
        except BaseException:
            wait(launches)
            self.players = [future.result() for future in launches if future.exception() is None]
            self.close()
            raise

    @property
    def training_behaviors(self):
        return self.specs

    def set_env_parameters(self, config=None):
        if config:
            for player in self.players:
                player.pending.update(config)

    def _submit(self, player, actions, reset=False):
        changes = player.pending
        player.pending = {}
        self.inflight[player.index] = self.pool.submit(player.exchange, actions, changes, reset)

    def _collect(self, completed):
        results = []
        for player in self.players:
            future = self.inflight.get(player.index)
            if future not in completed:
                continue
            del self.inflight[player.index]
            player.previous = future.result()
            self.specs.update(player.env.behavior_specs)
            results.append(player.previous)
        return results

    def _reset_env(self, config=None):
        wait(self.inflight.values())
        self._collect(set(self.inflight.values()))
        self.set_env_parameters(config)
        for player in self.players:
            self._submit(player, {}, reset=True)
        done, _ = wait(self.inflight.values())
        return self._collect(done)

    def _step(self):
        for player in self.players:
            if player.index in self.inflight:
                continue
            actions = {name: self.policies[name].get_action(steps[0], player.index)
                       for name, steps in player.previous.current_all_step_result.items() if name in self.policies}
            self._submit(player, actions)
        wait(self.inflight.values(), return_when=FIRST_COMPLETED)
        return self._collect({future for future in self.inflight.values() if future.done()})

    def close(self):
        wait(self.inflight.values())
        try:
            closures = [self.pool.submit(player.env.close) for player in self.players]
            for future in closures:
                future.result()
        finally:
            self.pool.shutdown()
