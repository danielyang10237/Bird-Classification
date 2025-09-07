# Standard Library
import argparse
import calendar
import datetime
import json

from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Final

# Third Party
from depy.backpopulation_tools.holiday_calendar import is_holiday
from jinja2 import Environment, FileSystemLoader
from rig import (
    DataFactoryConnectionType,
    DataObject,
    DataObjectManager,
    DataObjectStoreLocation,
    EntryFilter,
    MetadataProvider,
    Node,
    ObjectType,
    Pipeline,
    QueryFilter,
    StorageType,
    df_metadata,
    get_module_logger,
    rf_graph,
    rf_node,
)
from rig.common.lib import shell
from rig.common.lib.parse import DATE_FORMAT
from rig.data_factory.lib.df_connection.arg_parser import add_df_conn_select_args
from rig.data_factory.lib.metadata.providers.file_format import FileFormat

# Library
from clupy.mir.lib.data_factory import (
    MIR_DOS_PROD_DATASET_NAME,
    MIR_DOS_PROD_VERSION,
    MIR_DOS_REGISTRY_NAME,
)
from clupy.shared.binary_runner import (
    BuildType,
    add_build_type_arg,
    dataobject_context,
    get_app_binary,
    run_cluster_app,
)
from clupy.shared.constants import DEFAULT_TIMEZONE, NANOS_PER_SECOND
from clupy.shared.graph_arguments import (
    add_common_date_range_args,
    get_date_range_from_args,
)


_LOGGER: Final = get_module_logger(__name__)

_MIR_DOS_PROD_EXTRACTION_DEFAULT_INPUT_REGISTRY: Final = "OD_options_data_products"
_MIR_DOS_PROD_EXTRACTION_DEFAULT_INPUT_DATASET: Final = "ODP_D1_OPTION_SIGNAL_BROADCAST_CAPTURE"
_MIR_DOS_PROD_EXTRACTION_REFERENCE_REGISTRY_CI: Final = "OPTIONS_mir_datasets_ci"
_MIR_DOS_PROD_EXTRACTION_REFERENCE_DATASET_CI: Final = "DOS_PROD_EXTRACTION_CI"
_MIR_DOS_PROD_EXTRACTION_BINARY_NAME: Final = "mir_dos_prod_extraction"

_MIR_DOS_PROD_TRADING_HOUR_CUTOFF: Final = datetime.time(17, 0, 0, 0)

_COLOS_REGULAR_HOURS: Final = ["au", "ca", "mb", "sd", "sf"]
_COLOS_EXTENDED_HOURS: Final = ["au", "sf"]


@df_metadata(name="MIR_DOS_PROD_EXTRACTION_DATASET_ENTRY_INPUTS", supports=ObjectType.DATASET_ENTRY)
@dataclass
class _MirDosProdExtractionInputEntryMetadata(MetadataProvider):
    inputs: dict = field(default_factory=dict)


@df_metadata(name="MIR_DOS_PROD_EXTRACTION_VERIFICATION_METADATA", supports=ObjectType.DATASET_ENTRY)
@dataclass
class _MirDosProdExtractionVerificationMetadata(MetadataProvider):
    included_run_ids_have_all_ordered_sequence_numbers: dict[str, bool] = field(default_factory=dict)
    included_versions: list[str] = field(default_factory=list)
    timestamps_monotonically_increasing: bool = True
    first_sequence_number: int = 0
    last_sequence_number: int = 0
    _first_timestamp: str = ""
    _last_timestamp: str = ""
    empty: bool = True


@dataclass(frozen=True)
class _MirDosProdExtractionRunConfig:
    output_conn_type: DataFactoryConnectionType
    output_data_registry: str
    output_dataset_name: str
    dates: list[datetime.date]
    colos: set[str]
    build_type: BuildType
    ci: bool


def _convert_nanos_to_timestamp_string(timestamp_nanos: int) -> str:
    timestamp_seconds = timestamp_nanos / NANOS_PER_SECOND
    datetime_obj = datetime.datetime.fromtimestamp(timestamp_seconds, tz=DEFAULT_TIMEZONE)
    return datetime_obj.strftime("%Y-%m-%dT%H:%M:%S")


def _build_sentinel_key(date: datetime.date, colo: str) -> str:
    formatted_date_str = date.strftime(DATE_FORMAT)
    return f"{formatted_date_str}.{colo}"


def _get_weekdays_in_range(start_date: datetime.date, end_date: datetime.date) -> list[datetime.date]:
    weekdays_in_range: list[datetime.date] = []
    current_date = start_date
    while current_date <= end_date:
        if current_date.weekday() not in [calendar.SATURDAY, calendar.SUNDAY]:
            weekdays_in_range.append(current_date)
        current_date += datetime.timedelta(days=1)
    return weekdays_in_range


def _parse_args(args: list[str]) -> argparse.Namespace:
    if "--ci" in args:
        args = list(args)
        args += [
            "-s",
            "--regenerate",
            "--build-type",
            "local_build",
            "--date",
            "20250702",
            "--registry-override",
            "OPTIONS_mir_datasets_ci",
            "--dataset-override",
            "DOS_PROD_EXTRACTION_CI",
            "--colos",
            "mb",
        ]

    parser = argparse.ArgumentParser(description="Run the MIR DOS prod extraction graph.")
    parser.add_argument(
        "--registry-override",
        action="store",
        help=f"Set the output registry. Defaults to {MIR_DOS_REGISTRY_NAME}.",
    )
    parser.add_argument(
        "--dataset-override",
        action="store",
        help=f"Set the output dataset name. Defaults to {MIR_DOS_PROD_DATASET_NAME}.",
    )
    parser.add_argument(
        "--colos",
        action="store",
        help="Set the colos to run the MIR DOS prod extraction for. Defaults to all colos.",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate datasets. If true, existing outputs will be overwritten.",
    )
    parser.add_argument(
        "--ci",
        action="store_true",
        help="Run the CI graph.",
    )
    add_df_conn_select_args(parser)
    add_build_type_arg(parser)
    add_common_date_range_args(parser, "The date or date range to run the MIR DOS prod extraction for. YYYYMMDD format.")
    return parser.parse_args(args)


def _get_run_config(parsed_args: argparse.Namespace, pipeline: Pipeline) -> _MirDosProdExtractionRunConfig:
    output_conn_type = DataFactoryConnectionType.from_args(parsed_args)

    start_date, end_date = get_date_range_from_args(parsed_args)

    output_registry = parsed_args.registry_override if parsed_args.registry_override else MIR_DOS_REGISTRY_NAME
    output_dataset_name = parsed_args.dataset_override if parsed_args.dataset_override else MIR_DOS_PROD_DATASET_NAME
    if parsed_args.ci:
        output_dataset_name = f"{output_dataset_name}_{pipeline.pipeline_name.value}"
    colos = set(parsed_args.colos if parsed_args.colos else _COLOS_REGULAR_HOURS)

    return _MirDosProdExtractionRunConfig(
        output_conn_type=output_conn_type,
        output_data_registry=output_registry,
        output_dataset_name=output_dataset_name,
        dates=_get_weekdays_in_range(start_date, end_date),
        colos=colos,
        build_type=parsed_args.build_type,
        ci=parsed_args.ci,
    )


def _build_sentinel_file_json(processed_file_names: list[str], output_dataset_name: str) -> str:
    sentinel_entries = [{"dataset": output_dataset_name, "key": file_name} for file_name in sorted(processed_file_names)]
    return json.dumps({"entries": sentinel_entries}, indent=2)


def _build_extraction_config(
    input_data_object_manager: DataObjectManager,
    current_date: datetime.date,
    colo: str,
    binary_output_directory: Path,
    temp_sandbox: Path,
) -> Path:
    template_dir = Path(__file__).parent / "config_templates"
    env = Environment(loader=FileSystemLoader(template_dir))
    template = env.get_template("mir_dos_prod_extraction.xml")

    previous_date = current_date - datetime.timedelta(days=1)

    input_pcap_data_objects: list[DataObject] = []

    for date in [previous_date, current_date]:
        entry_filter = EntryFilter(query=QueryFilter().key_startswith(_build_sentinel_key(date, colo)))
        dataset_entries = input_data_object_manager.prefetch_dataset(
            _MIR_DOS_PROD_EXTRACTION_DEFAULT_INPUT_DATASET, StorageType.S3, entry_filter=entry_filter
        )

        for entry_id, entry in dataset_entries.entries.items():
            if entry_id.key != _build_sentinel_key(date, colo):
                input_pcap_data_objects.append(DataObject.from_dataset_entry(entry))

    if not input_pcap_data_objects:
        raise ValueError(f"No input PCAP data objects found for {colo} on {current_date.strftime(DATE_FORMAT)}")

    previous_date_5pm_ct = DEFAULT_TIMEZONE.localize(datetime.datetime.combine(previous_date, _MIR_DOS_PROD_TRADING_HOUR_CUTOFF))
    current_date_5pm_ct = DEFAULT_TIMEZONE.localize(datetime.datetime.combine(current_date, _MIR_DOS_PROD_TRADING_HOUR_CUTOFF))
    start_timestamp_nanos = int(previous_date_5pm_ct.timestamp() * NANOS_PER_SECOND)
    end_timestamp_nanos = int(current_date_5pm_ct.timestamp() * NANOS_PER_SECOND)

    template_vars: dict[str, Any] = {
        "input_objects": input_pcap_data_objects,
        "start_timestamp": start_timestamp_nanos,
        "end_timestamp": end_timestamp_nanos,
        "output_dir": str(binary_output_directory),
    }

    rendered_config = template.render(**template_vars)
    extraction_config_path = temp_sandbox / f"mir_dos_prod_extraction_{colo}.xml"
    extraction_config_path.write_text(rendered_config, encoding="utf-8")

    _LOGGER.info(f"\n{rendered_config}")

    return extraction_config_path


def _build_output_file_metadata(
    output_file_metadata_json: dict,
    run_id_metadata_json: dict,
) -> tuple[_MirDosProdExtractionInputEntryMetadata, _MirDosProdExtractionVerificationMetadata]:
    input_urls = [url for url in output_file_metadata_json["input_pcap_files_list"]]
    input_entry_metadata = _MirDosProdExtractionInputEntryMetadata(inputs={_MIR_DOS_PROD_EXTRACTION_DEFAULT_INPUT_DATASET: input_urls})

    included_run_ids_have_all_ordered_sequence_numbers = {
        run_id: run_id_metadata_json[run_id] for run_id in output_file_metadata_json["included_run_ids_list"]
    }

    empty = output_file_metadata_json["empty"]
    verification_metadata = _MirDosProdExtractionVerificationMetadata(
        included_run_ids_have_all_ordered_sequence_numbers=included_run_ids_have_all_ordered_sequence_numbers,
        included_versions=output_file_metadata_json["included_versions_list"],
        timestamps_monotonically_increasing=output_file_metadata_json["timestamps_monotonically_increasing"],
        first_sequence_number=output_file_metadata_json["first_sequence_number"],
        last_sequence_number=output_file_metadata_json["last_sequence_number"],
        _first_timestamp="" if empty else _convert_nanos_to_timestamp_string(output_file_metadata_json["first_timestamp_nanos"]),
        _last_timestamp="" if empty else _convert_nanos_to_timestamp_string(output_file_metadata_json["last_timestamp_nanos"]),
        empty=empty,
    )

    return input_entry_metadata, verification_metadata


def _store_extraction_outputs(
    output_data_object_manager: DataObjectManager,
    output_dataset_name: str,
    binary_output_directory: Path,
    sentinel_key_prefix: str,
    regenerate: bool,
) -> list[str]:
    processed_file_names: list[str] = []
    output_files: list[Path] = list(binary_output_directory.iterdir())

    for output_file in output_files:
        if ".finished" in output_file.name or ".json" in output_file.name:
            continue

        output_file_metadata_path = binary_output_directory / (output_file.name + ".json")
        processed_file_names.append(output_file.name)
        output_data_object = DataObject(str(output_file))
        output_data_object.set_file_format(FileFormat.REPLAY)

        with open(output_file_metadata_path, "r") as f:
            output_file_metadata_json = json.load(f)

        run_id_metadata_path = binary_output_directory / "run_id_metadata.json"
        with open(run_id_metadata_path, "r") as f:
            run_id_metadata_json = json.load(f)

        input_entry_metadata, verification_metadata = _build_output_file_metadata(output_file_metadata_json, run_id_metadata_json)
        output_data_object.update_metadata(input_entry_metadata)
        output_data_object.update_metadata(verification_metadata)

        output_store_location = DataObjectStoreLocation(
            output_dataset_name,
            sentinel_key_prefix + f".{output_file.name}",
            version=MIR_DOS_PROD_VERSION,
        )
        output_data_object_manager.store_immediate(output_data_object, store_location=output_store_location, overwrite=regenerate)

    return processed_file_names


def _get_active_colos_by_date(date: datetime.date) -> list[str]:
    if is_holiday(date) or date.weekday() == calendar.SUNDAY:
        return _COLOS_EXTENDED_HOURS
    else:
        return _COLOS_REGULAR_HOURS


def _get_sentinel_dependencies(input_data_object_manager: DataObjectManager, current_date: datetime.date, colo: str) -> list[Node[Any, DataObject]]:
    dependencies: list[Node[Any, DataObject]] = []

    dependencies.append(
        input_data_object_manager.fetch_dependency(
            store_location=DataObjectStoreLocation(
                dataset_name=_MIR_DOS_PROD_EXTRACTION_DEFAULT_INPUT_DATASET, entry_key=_build_sentinel_key(current_date, colo)
            )
        )
    )

    previous_date = current_date - datetime.timedelta(days=1)
    if colo in _get_active_colos_by_date(previous_date):
        dependencies.append(
            input_data_object_manager.fetch_dependency(
                store_location=DataObjectStoreLocation(
                    dataset_name=_MIR_DOS_PROD_EXTRACTION_DEFAULT_INPUT_DATASET, entry_key=_build_sentinel_key(previous_date, colo)
                )
            )
        )

    return dependencies


def _compare_entry_metadata(candidate_metadata: dict[str, Any], reference_metadata: dict[str, Any], entry_key: str) -> bool:
    fields_to_compare = [
        "MIR_DOS_PROD_EXTRACTION_VERIFICATION_METADATA",
        "MIR_DOS_PROD_EXTRACTION_DATASET_ENTRY_INPUTS",
    ]

    for field in fields_to_compare:
        candidate_field_data = candidate_metadata.get(field)
        reference_field_data = reference_metadata.get(field)

        if candidate_field_data != reference_field_data:
            return False

    return True


@rf_node(timeout=timedelta(minutes=10), mem_gb=10, cluster=True, num_retries=0)
def _compare_extraction_outputs(
    output_data_object_manager: DataObjectManager,
    output_dataset_name: str,
    reference_data_object_manager: DataObjectManager,
    reference_dataset_name: str,
    sentinel_key_prefix: str,
) -> None:
    output_dataset = output_data_object_manager.prefetch_dataset(output_dataset_name, StorageType.S3)
    reference_dataset = reference_data_object_manager.prefetch_dataset(reference_dataset_name, StorageType.S3)

    output_entries = output_dataset.entries
    reference_entries = reference_dataset.entries

    output_keys = set(output_entries.keys())
    reference_keys = set(reference_entries.keys())

    if output_keys != reference_keys:
        missing_in_output = reference_keys - output_keys
        extra_in_output = output_keys - reference_keys
        raise ValueError(f"Datasets do not have identical entries.\n Missing from output: {missing_in_output}\n Extra in output: {extra_in_output}")

    for key, reference_entry in reference_entries.items():
        if key.key == sentinel_key_prefix:
            continue

        candidate_entry = output_entries[key]
        reference_object = DataObject.from_dataset_entry(reference_entry)
        candidate_object = DataObject.from_dataset_entry(candidate_entry)
        downloaded_reference_object = reference_object.download()
        downloaded_candidate_object = candidate_object.download()

        reference_cksum = shell.execute(f"cksum {downloaded_reference_object.as_posix()} | awk '{{ print $1 }}'")
        candidate_cksum = shell.execute(f"cksum {downloaded_candidate_object.as_posix()} | awk '{{ print $1 }}'")

        if reference_cksum != candidate_cksum:
            raise ValueError(f"Checksum mismatch for entry {key}")

        candidate_metadata = candidate_object.get_metadata_dict()
        reference_metadata = reference_object.get_metadata_dict()

        if not _compare_entry_metadata(candidate_metadata, reference_metadata, key):
            raise ValueError(f"Metadata mismatch for entry {key}")


@rf_node(cluster=True, timeout=timedelta(hours=8), mem_gb=16)
def _extract_colo_data(
    input_data_object_manager: DataObjectManager,
    output_data_object_manager: DataObjectManager,
    output_dataset_name: str,
    current_date: datetime.date,
    colo: str,
    extraction_executable: DataObject,
    regenerate: bool,
) -> DataObject:
    processed_file_names: list[str] = []

    with dataobject_context() as temp_sandbox:
        executable_path: Path = extraction_executable.download_to_cwd()

        binary_output_directory = temp_sandbox / f"outputs_{colo}"
        binary_output_directory.mkdir()

        config_path = _build_extraction_config(input_data_object_manager, current_date, colo, binary_output_directory, temp_sandbox)

        run_cluster_app(
            app_name=_MIR_DOS_PROD_EXTRACTION_BINARY_NAME,
            app_path=executable_path,
            command_args=f"-c {str(config_path)}",
            dirpath=temp_sandbox,
            timeout=timedelta(minutes=30),
        )
        processed_file_names = _store_extraction_outputs(
            output_data_object_manager=output_data_object_manager,
            output_dataset_name=output_dataset_name,
            binary_output_directory=binary_output_directory,
            sentinel_key_prefix=_build_sentinel_key(current_date, colo),
            regenerate=regenerate,
        )

    sentinel_file_obj = DataObject()
    with sentinel_file_obj.open("w") as f:
        f.write(_build_sentinel_file_json(processed_file_names, output_dataset_name))
    sentinel_file_obj.set_file_format(FileFormat.JSON)

    return sentinel_file_obj


@rf_graph(name="mir_dos_prod_extraction")
def mir_dos_prod_extraction_graph(pipeline: Pipeline, args: list[str]) -> list[Node]:
    parsed_args = _parse_args(args)

    run_config = _get_run_config(parsed_args, pipeline)

    pipeline.enable_aws_cluster()

    input_data_object_manager = DataObjectManager(
        registry_name=_MIR_DOS_PROD_EXTRACTION_DEFAULT_INPUT_REGISTRY, conn_type=DataFactoryConnectionType.RESEARCH
    )
    output_data_object_manager = DataObjectManager(registry_name=run_config.output_data_registry, conn_type=run_config.output_conn_type, allow_writes=True)

    extraction_executable = get_app_binary(_MIR_DOS_PROD_EXTRACTION_BINARY_NAME, run_config.build_type)

    nodes: list[Node] = []
    for current_date in run_config.dates:
        active_colos = _get_active_colos_by_date(current_date)
        colos_to_process = [colo for colo in active_colos if colo in run_config.colos]

        for colo in colos_to_process:
            sentinel_dependencies = _get_sentinel_dependencies(input_data_object_manager, current_date, colo)

            sentinel_file_obj = _extract_colo_data(
                input_data_object_manager=input_data_object_manager,
                output_data_object_manager=output_data_object_manager,
                output_dataset_name=run_config.output_dataset_name,
                current_date=current_date,
                colo=colo,
                extraction_executable=extraction_executable,
                regenerate=parsed_args.regenerate,
            ).with_suffix(f"{colo}_{current_date.strftime(DATE_FORMAT)}")
            sentinel_file_obj.requires(sentinel_dependencies)

            nodes.append(
                output_data_object_manager.store(
                    sentinel_file_obj,
                    DataObjectStoreLocation(
                        dataset_name=run_config.output_dataset_name,
                        entry_key=_build_sentinel_key(current_date, colo),
                        version=MIR_DOS_PROD_VERSION,
                    ),
                    overwrite=parsed_args.regenerate,
                )
            )

            if run_config.ci:
                reference_data_object_manager = DataObjectManager(
                    registry_name=_MIR_DOS_PROD_EXTRACTION_REFERENCE_REGISTRY_CI, conn_type=DataFactoryConnectionType.RESEARCH
                )

                comparison_node = _compare_extraction_outputs(
                    output_data_object_manager=output_data_object_manager,
                    output_dataset_name=run_config.output_dataset_name,
                    reference_data_object_manager=reference_data_object_manager,
                    reference_dataset_name=_MIR_DOS_PROD_EXTRACTION_REFERENCE_DATASET_CI,
                    sentinel_key_prefix=_build_sentinel_key(current_date, colo),
                ).with_suffix(f"{colo}_{current_date.strftime(DATE_FORMAT)}")

                comparison_node.requires(sentinel_file_obj)
                nodes.append(comparison_node)

    return nodes