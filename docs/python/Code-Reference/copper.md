# `ezpz.copper`

- Source: [ezpz/`copper.py`](https://github.com/saforem2/ezpz/blob/main/src/ezpz/copper.py)
- User guide: [`ezpz launch --copper`](../../cli/launch/copper.md)
- Requires: an active PBS allocation, a Copper-capable system (Aurora/Sunspot),
  and the facility launcher scripts (`launch_copper_aurora.sh` and matching
  `stop_` script) on `PATH` or discoverable via `module load copper`.

Use this module to start/stop ALCF Copper, a read-only FUSE+RPC cache that
serves one shared copy of a tree from a near-cache to every rank in the job.
It is aimed at massively concurrent, read-mostly startup I/O (e.g. every rank
importing the same multi-GB Python environment at job start). Only the paths
you route are exposed through the mount.

`ezpz launch --copper` is the supported entry point; the functions below are
public so the launcher can drive Copper and so tests can stub the
shell-outs. Most users should not call them directly.

::: ezpz.copper
    options:
      show_root_heading: false
      members:
        - CopperConfig
        - CopperError
        - copper_path
        - default_mount
        - default_log_dir
        - default_routed_paths
        - prepare_copper_config
        - start_copper
        - stop_copper
        - copper_prefix
        - describe_config
