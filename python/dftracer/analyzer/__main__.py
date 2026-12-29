import argparse
from pathlib import Path

from . import init_analyzer
from .config import CONFIG_GROUPS, Config, load_config, resolve_config
from .overrides import ConfigError, add_config_arguments, format_config
from .utils.log_utils import console_block


def main() -> None:
    parser = argparse.ArgumentParser(prog="dfanalyzer", description="DFAnalyzer: Data Flow Analyzer")
    add_config_arguments(parser, Config(), CONFIG_GROUPS)
    args = parser.parse_intermixed_args()
    try:
        config = resolve_config(load_config(args.overrides))
        if args.print_config:
            print(format_config(config, CONFIG_GROUPS), end="")
            return
        if config.trace_path is None:
            raise ConfigError("trace_path=<path to the traces> is required")
    except ConfigError as e:
        parser.error(str(e))

    dfa = init_analyzer(config, block=console_block)
    # Kept next to the log and the checkpoints, to tell later what they were made with.
    Path(dfa.config.run_dir, "config.yaml").write_text(format_config(dfa.config, CONFIG_GROUPS), encoding="utf-8")

    result = dfa.analyze_trace()

    with console_block("Output"):
        dfa.output.handle_result(result=result)

    with console_block("Cluster teardown"):
        dfa.shutdown()


if __name__ == "__main__":
    main()
