"""One Unity player already batches 16 agents; avoid an extra Python IPC hop."""
from mlagents.trainers.simple_env_manager import SimpleEnvManager
from mlagents.trainers.env_manager import EnvironmentStep
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfig, EngineConfigurationChannel
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel


class SingleProcessEnvManager(SimpleEnvManager):
    def __init__(self, factory, options, n_env):
        if n_env != 1 or options.env_settings.env_path is None:
            raise ValueError("Direct environment mode requires exactly one standalone Unity player")
        parameters = EnvironmentParametersChannel()
        self.stats = StatsSideChannel()
        engine = EngineConfigurationChannel()
        settings = options.engine_settings
        engine.set_configuration(EngineConfig(width=settings.width, height=settings.height,
            quality_level=settings.quality_level, time_scale=settings.time_scale,
            target_frame_rate=settings.target_frame_rate, capture_frame_rate=settings.capture_frame_rate))
        super().__init__(factory(0, [parameters, self.stats, engine]), parameters)

    def _step(self):
        actions = self._take_step(self.previous_step)
        self.previous_all_action_info = actions
        for name, info in actions.items():
            # An all-terminal frame carries ActionInfo.empty(), not an ActionTuple.
            if len(info.agent_ids): self.env.set_actions(name, info.env_action)
        self.env.step()
        step = EnvironmentStep(self._generate_all_results(), 0, actions, self.stats.get_and_reset_stats())
        self.previous_step = step
        return [step]
