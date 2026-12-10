import logging

from datasets import load_dataset

from ragent_core.data_sources import (
    DataSourceSpec,
    filter_by_word_count,
    keep_only_core_columns,
)

logger = logging.getLogger(__name__)


def load_data_source() -> DataSourceSpec:
    logger.info(
        "Loading and normalizing common-pile/usgpo_filtered dataset for QA generation"
    )

    dataset = load_dataset("common-pile/usgpo_filtered", split="train")

    def _formatter(example, index):
        text = example.get("text") or ""
        title = example.get("title") or ""
        if title and text and not text.lstrip().startswith(f"# {title}"):
            merged_text = f"# {title}\n\n{text}"
        else:
            merged_text = text or title
        return {
            "id": index,
            "title": title,
            "text": merged_text,
        }

    dataset = dataset.map(_formatter, with_indices=True)
    dataset = filter_by_word_count(dataset)
    dataset = keep_only_core_columns(dataset)
    description = (
        "This dataset contains official documents published by the United States "
        "Government Publishing Office, including Federal Register issues, "
        "congressional bills and hearing transcripts, the Code of Federal "
        "Regulations, budget reports, economic indicators, and other federal "
        "publications. Documents are public-domain, long-form government prose."
    )
    return DataSourceSpec(
        dataset=dataset, name="common_pile_usgpo_filtered", description=description
    )
