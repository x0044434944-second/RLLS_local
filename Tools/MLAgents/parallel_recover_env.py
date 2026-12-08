"""Keep cloned Unity Players on distinct Recover episode streams."""


def with_worker_seeds(create_factory):
    def factory_for_workers(env_path, no_graphics, seed, start_port, env_args, log_folder):
        args = list(env_args or ())
        if "--recover-seed" in args:
            index = args.index("--recover-seed")
            recover_seed = int(args[index + 1])
            del args[index:index + 2]
        else:
            recover_seed = seed
        if any(arg.lower() == "-logfile" for arg in args):
            raise ValueError("Parallel Recover Players need their separate default Player logs")

        def create(worker_id, channels):
            worker_args = args + ["--recover-seed", str(recover_seed + 104729 * worker_id)]
            connect = create_factory(env_path, no_graphics, seed, start_port, worker_args, log_folder)
            return connect(worker_id, channels)

        return create

    return factory_for_workers
