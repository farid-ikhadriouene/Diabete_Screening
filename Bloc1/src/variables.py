"""Contrat technique des colonnes conservées par le pipeline."""

TARGET_RAW = "DIABETE4"
TARGET = "diabetes_reported"
WEIGHT_RAW = "_LLCPWT"
WEIGHT = "survey_weight"

SELECTED_VARIABLES = {
    "_BMI5": {"clean_name": "bmi", "data_type": "continuous"},
    "MENTHLTH": {"clean_name": "mental_health_days", "data_type": "continuous"},
    "PHYSHLTH": {"clean_name": "physical_health_days", "data_type": "continuous"},
    "GENHLTH": {"clean_name": "general_health", "data_type": "ordinal"},
    "_AGEG5YR": {"clean_name": "age_group", "data_type": "ordinal"},
    "EDUCA": {"clean_name": "education", "data_type": "ordinal"},
    "INCOME3": {"clean_name": "income", "data_type": "ordinal"},
    "SEXVAR": {"clean_name": "sex", "data_type": "binary"},
    "MEDCOST1": {"clean_name": "medical_cost_barrier", "data_type": "binary"},
    "_RFSMOK3": {"clean_name": "current_smoker", "data_type": "binary"},
    "_TOTINDA": {"clean_name": "physical_inactivity", "data_type": "binary"},
    "_RFHYPE6": {"clean_name": "high_blood_pressure", "data_type": "binary"},
    "_RFCHOL3": {"clean_name": "high_cholesterol", "data_type": "binary"},
    "_RFDRHV8": {"clean_name": "heavy_drinking", "data_type": "binary"},
}

RAW_VARIABLE_COLUMNS = list(SELECTED_VARIABLES)
RAW_SELECTED_COLUMNS = [TARGET_RAW, *RAW_VARIABLE_COLUMNS, WEIGHT_RAW]
CLEAN_VARIABLE_COLUMNS = [item["clean_name"] for item in SELECTED_VARIABLES.values()]
CLEAN_SELECTED_COLUMNS = [TARGET, *CLEAN_VARIABLE_COLUMNS, WEIGHT]

RAW_TO_CLEAN = {
    **{
        raw_name: values["clean_name"]
        for raw_name, values in SELECTED_VARIABLES.items()
    },
    WEIGHT_RAW: WEIGHT,
}

CONTINUOUS_COLUMNS = {
    "bmi",
    "mental_health_days",
    "physical_health_days",
}

ORDINAL_COLUMNS = {
    "general_health",
    "age_group",
    "education",
    "income",
}

BINARY_COLUMNS = {
    "sex",
    "medical_cost_barrier",
    "current_smoker",
    "physical_inactivity",
    "high_blood_pressure",
    "high_cholesterol",
    "heavy_drinking",
}

YES_IS_1 = {"medical_cost_barrier"}
YES_IS_2 = {
    "current_smoker",
    "physical_inactivity",
    "high_blood_pressure",
    "high_cholesterol",
    "heavy_drinking",
}

MISSING_CODES = {
    "general_health": {7, 9},
    "mental_health_days": {77, 99},
    "physical_health_days": {77, 99},
    "age_group": {14},
    "education": {9},
    "income": {77, 99},
    "medical_cost_barrier": {7, 9},
    "current_smoker": {9},
    "physical_inactivity": {9},
    "high_blood_pressure": {9},
    "high_cholesterol": {9},
    "heavy_drinking": {9},
}

VALID_RANGES = {
    "bmi": (10.0, 80.0),
    "mental_health_days": (0.0, 30.0),
    "physical_health_days": (0.0, 30.0),
    "general_health": (1, 5),
    "age_group": (1, 13),
    "education": (1, 6),
    "income": (1, 11),
}

UNKNOWN_CATEGORY = -1
UNKNOWN_CONTINUOUS = -1.0

CLEANING_RULES = [
    ("all", "Suppression des lignes dupliquées"),
    (TARGET_RAW, "Conservation des modalités 1 et 3, puis recodage en 1 et 0"),
    ("MENTHLTH", "La modalité 88 est convertie en 0 jour"),
    ("PHYSHLTH", "La modalité 88 est convertie en 0 jour"),
    ("_BMI5", "Conversion en IMC par division par 100"),
    ("categorical", "Refus et réponses inconnues convertis en modalité -1"),
    ("continuous", "Valeurs absentes ou hors plage converties en -1.0"),
    (WEIGHT_RAW, "Conservation des poids strictement positifs"),
]
