"""Extraction du catalogue des variables à partir du codebook HTML."""

from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from src.variables import SELECTED_VARIABLES, TARGET_RAW, WEIGHT_RAW

META_FIELDS = {
    "SAS Variable Name": "variable",
    "Label": "label",
    "Section Name": "section_name",
    "Section Number": "section_number",
    "Question Number": "question_number",
    "Column": "column_position",
    "Type of Variable": "variable_type",
    "Question": "question",
}


def parse_codebook_html(html_path: Path) -> pd.DataFrame:
    """Retourne une ligne par modalité trouvée dans le codebook."""
    soup = BeautifulSoup(html_path.read_bytes(), "lxml")
    records: list[dict[str, str]] = []

    for table in soup.find_all("table", class_="table"):
        meta_cell = table.find("td", class_="linecontent")
        if meta_cell is None:
            continue

        raw_metadata: dict[str, str] = {}
        text = meta_cell.get_text(separator="\n").replace("\xa0", " ")
        for line in text.splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            raw_metadata[key.strip()] = " ".join(value.split())

        metadata = {
            output_name: raw_metadata.get(source_name, "")
            for source_name, output_name in META_FIELDS.items()
        }
        if not metadata["variable"]:
            continue

        value_rows = []
        for row in table.select("tbody tr"):
            cells = [
                " ".join(cell.get_text(" ", strip=True).replace("\xa0", " ").split())
                for cell in row.find_all("td")
            ]
            if len(cells) == 5:
                value_rows.append(cells)

        if value_rows:
            for cells in value_rows:
                records.append(
                    {
                        **metadata,
                        "value": cells[0],
                        "value_label": cells[1],
                        "frequency": cells[2],
                        "percentage": cells[3],
                        "weighted_percentage": cells[4],
                    }
                )
        else:
            records.append({**metadata, "value": "", "value_label": ""})

    dataframe = pd.DataFrame(records)
    if dataframe.empty:
        raise ValueError("Aucune variable détectée dans le codebook HTML.")
    return dataframe


def build_variable_catalog(codebook_rows: pd.DataFrame) -> pd.DataFrame:
    metadata_columns = [
        "variable",
        "label",
        "section_name",
        "section_number",
        "question_number",
        "column_position",
        "variable_type",
        "question",
    ]
    catalog = (
        codebook_rows[metadata_columns]
        .drop_duplicates(subset=["variable"], keep="first")
        .reset_index(drop=True)
    )
    modality_counts = (
        codebook_rows.groupby("variable", dropna=False)["value"]
        .apply(lambda values: int((values.astype(str).str.strip() != "").sum()))
        .rename("modality_count")
        .reset_index()
    )
    return catalog.merge(modality_counts, on="variable", how="left")


def build_variable_selection(catalog: pd.DataFrame) -> pd.DataFrame:
    selected_names = set(SELECTED_VARIABLES) | {TARGET_RAW, WEIGHT_RAW}
    missing = sorted(selected_names - set(catalog["variable"]))
    if missing:
        raise KeyError(f"Variables sélectionnées absentes du codebook : {missing}")

    selection = catalog[catalog["variable"].isin(selected_names)].copy()
    selection["role"] = "variable_descriptive"
    selection.loc[selection["variable"] == TARGET_RAW, "role"] = "variable_reponse"
    selection.loc[selection["variable"] == WEIGHT_RAW, "role"] = "poids_enquete"

    clean_names = {
        name: values["clean_name"] for name, values in SELECTED_VARIABLES.items()
    }
    data_types = {
        name: values["data_type"] for name, values in SELECTED_VARIABLES.items()
    }
    selection["clean_name"] = selection["variable"].map(clean_names).fillna("")
    selection["data_type"] = selection["variable"].map(data_types).fillna("")

    return selection.sort_values(["role", "variable"]).reset_index(drop=True)
