from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = APP_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "l2_prod_feb_xgboost.joblib"
CATALOG_PATH = ARTIFACTS_DIR / "feb_feature_catalog.csv"
LABELS_PATH = ARTIFACTS_DIR / "feature_labels.csv"
TOP_FEATURE_COUNT = 40

st.set_page_config(page_title="Instroomkans van een studiekiezer", page_icon="🎓")
st.title("Wat is de kans dat een individuele studiekiezer instroomt?")
st.write(
    "Even terug in de tijd: Het is 1 februari 2025." 
)
st.write(
    "Stel jouw persoonlijke studiekeuzereis gedurende wervingsjaar 2024/2025 samen op basis van evenementen en opleidingen waarvoor je interesse hebt getoond. " \
    "Kies altijd minimaal één evenement en één opleiding. " 
)
st.write(
    "Het algoritme doet vandaag een voorspelling of jij in september 2025 gaat instromen. "\
    "Deze kans is gebaseerd op alle studiekiezers die jou voorgingen in wervingsjaren 2019/2020 t/m 2023/2024."
)

missing_files = [
    path.name for path in [MODEL_PATH, CATALOG_PATH] if not path.exists()
]

if missing_files:
    st.error(
        "Plaats deze verplichte bestanden in demo/artifacts/: "
        + ", ".join(missing_files)
    )
    st.stop()


@st.cache_resource
def load_model(path):
    return joblib.load(path)


@st.cache_data
def load_catalog(path):
    return pd.read_csv(path)


model = load_model(str(MODEL_PATH))
catalog = load_catalog(str(CATALOG_PATH))

required_columns = {
    "model_order",
    "feature",
    "checkbox_candidate",
    "prevalence",
    "n_present",
}

if not required_columns.issubset(catalog.columns):
    st.error("De featurecatalogus mist verplichte kolommen.")
    st.stop()

catalog["feature"] = catalog["feature"].astype(str)
catalog = catalog.sort_values("model_order").reset_index(drop=True)
model_features = catalog["feature"].tolist()

if len(model_features) != len(set(model_features)):
    st.error("De featurecatalogus bevat dubbele feature-namen.")
    st.stop()

labels = {}

if LABELS_PATH.exists():
    label_table = pd.read_csv(LABELS_PATH, dtype={"feature": "string"})
    if {"feature", "display_label"}.issubset(label_table.columns):
        label_table = label_table.dropna(subset=["feature", "display_label"])
        label_table = label_table.drop_duplicates(subset="feature", keep="first")
        labels = dict(zip(label_table["feature"].astype(str), label_table["display_label"].astype(str)))

eligible = catalog.loc[
    catalog["checkbox_candidate"].fillna(False)
    & (pd.to_numeric(catalog["n_present"], errors="coerce").fillna(0) > 0)
    & (
        pd.to_numeric(catalog["n_present"], errors="coerce").fillna(0)
        < pd.to_numeric(catalog["n_records"], errors="coerce").fillna(0)
    )
].copy()
eligible = eligible.sort_values("prevalence", ascending=False, na_position="last")

if eligible.empty:
    st.error("Er zijn geen binaire features met variatie in de trainingsdata.")
    st.stop()

feature_ids = eligible["feature"].tolist()
display_labels = {feature: labels.get(feature, feature) for feature in feature_ids}
label_counts = pd.Series(list(display_labels.values())).value_counts()


def option_label(feature):
    label = display_labels[feature]
    if label_counts.get(label, 0) > 1:
        return f"{label} ({feature})"
    return label


top_features = feature_ids[:TOP_FEATURE_COUNT]
other_features = feature_ids[TOP_FEATURE_COUNT:]
unavailable_count = len(model_features) - len(feature_ids)



with st.form("scenario_form"):
    st.subheader("Stel jouw studiekeuzereis samen:")
    selected_top = []
    columns = st.columns(2)

    for index, feature in enumerate(top_features):
        with columns[index % 2]:
            if st.checkbox(option_label(feature), key=f"top_{feature}"):
                selected_top.append(feature)

    selected_other = st.multiselect(
        "Zoek in overige activiteiten en opleidingen",
        options=other_features,
        format_func=option_label,
    )
    submitted = st.form_submit_button("Bereken instroomkans")

if submitted:
    selected_features = set(selected_top) | set(selected_other)
    input_data = pd.DataFrame(0, index=[0], columns=model_features, dtype="int64")

    for feature in selected_features:
        input_data.at[0, feature] = 1

    try:
        probability = float(model.predict_proba(input_data)[0, 1])
        st.metric("De kans dat deze persoon instroomt in september is:", f"{probability:.1%}")
        st.write("Geselecteerd:")
        st.write(
            [option_label(feature) for feature in feature_ids if feature in selected_features]
            or "Geen features geselecteerd"
        )
    except Exception as error:
        st.error("Het model kon deze invoer niet verwerken.")
        st.exception(error)

st.title("Gepersonaliseerde werving")
st.write(
    "Als we van elke individu van dit wervingsjaar de instroomkans weten, kun je daarop differentiëren."\
)
st.write(
    "Huidige situatie: We sturen alle 3000 mensen die zich voor de open dag van januari geregistreerd hebben een opvolgmail." 
)
st.write(
    "Mogelijke situatie: We sturen een mail naar de 1000 mensen met de hoogste instroomkans, een mail naar de 1000 mensen met de laagste instroomkans en de tussengroep ontvangt ook een mail. " \
    "Afhankelijk van de groep stuur je een boodschap die bij die groep past." 
)
st.write(
    "Vraag: Hoe zou jij de persoon uit je voorbeeld opvolgen?" 
)