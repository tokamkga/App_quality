import math
from pathlib import Path
import pandas as pd
import streamlit as st
from model import load_data, train, predict

CSV = Path(__file__).with_name('orange.csv')
st.set_page_config(page_title='Qualité des oranges', page_icon='🍊', layout='wide')
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,700&display=swap');
h1,h2,h3{font-family:'Fraunces',Georgia,serif!important;color:#1F3A23}
.verdict{text-align:center;background:#1F3A23;color:#FFFDF8;border-radius:28px 28px 120px 120px;padding:24px}
.verdict b{display:block;font:700 2rem 'Fraunces',Georgia,serif}
</style>""", unsafe_allow_html=True)

def tranche(score):
    """Orange coupée : une tranche allumée par point de qualité."""
    parts = ''
    for i in range(5):
        a, b = (math.radians(72 * j - 90) for j in (i, i + 1))
        parts += (f'<path d="M100 100 L{100+78*math.cos(a):.1f} {100+78*math.sin(a):.1f} '
                  f'A78 78 0 0 1 {100+78*math.cos(b):.1f} {100+78*math.sin(b):.1f}Z" '
                  f'fill="{"#FF8C1A" if i < score else "#FFE8C7"}" stroke="#FFF8E7" stroke-width="6"/>')
    return (f'<svg viewBox="0 0 200 200" width="240" role="img" aria-label="{score} sur 5">'
            f'<circle cx="100" cy="100" r="94" fill="#E8690B"/><circle cx="100" cy="100" r="85" fill="#FFF8E7"/>'
            f'{parts}<circle cx="100" cy="100" r="10" fill="#FFF8E7"/></svg>')

@st.cache_resource(show_spinner='Entraînement du modèle au premier lancement (1 à 3 minutes)…')
def get_model():
    return train(CSV)

X, _ = load_data(CSV)
model = get_model()

st.title('Quelle est la qualité de votre orange ?')
st.write('Renseignez ses caractéristiques pour obtenir une note de 1 à 5.')
left, right = st.columns([3, 2], gap='large')

def slider(col, label, step):
    s = X[col]
    cast = int if s.dtype.kind == 'i' else float
    return st.slider(label, cast(s.min()), cast(s.max()), cast(s.median()), cast(step))

with left, st.form('orange'):
    a, b = st.columns(2)
    with a:
        row = {'Size (cm)': slider('Size (cm)', 'Taille (cm)', .1),
               'Weight (g)': slider('Weight (g)', 'Poids (g)', 1),
               'Brix (Sweetness)': slider('Brix (Sweetness)', 'Sucre (degrés Brix)', .1),
               'pH (Acidity)': slider('pH (Acidity)', 'Acidité (pH)', .1)}
    with b:
        row['Softness (1-5)'] = slider('Softness (1-5)', 'Souplesse (1 à 5)', .5)
        row['HarvestTime (days)'] = slider('HarvestTime (days)', 'Jours depuis la récolte', 1)
        row['Ripeness (1-5)'] = slider('Ripeness (1-5)', 'Maturité (1 à 5)', .5)
        row['Color'] = st.selectbox('Couleur', sorted(X['Color'].unique()))
        row['Variety'] = st.selectbox('Variété', sorted(X['Variety'].unique()))
    defaut = st.selectbox('Défaut visible', sorted(X['blemish_type'].unique(),
                          key=lambda v: (v != 'Aucun', v)))
    go = st.form_submit_button('Noter cette orange', type='primary', use_container_width=True)

with right:
    if go:
        row['has_blemish'] = int(defaut != 'Aucun')
        row['blemish_type'] = defaut
        p = predict(model, pd.DataFrame([row])[X.columns])
        note = int(p.argmax()) + 1
        nom = ['Très faible', 'Faible', 'Moyenne', 'Bonne', 'Excellente'][note - 1]
        st.markdown(f'<div class="verdict">{tranche(note)}<b>{note} / 5</b>Qualité {nom.lower()}</div>',
                    unsafe_allow_html=True)
        st.subheader('Probabilité de chaque note')
        for i, v in enumerate(p):
            st.progress(float(v), text=f'Note {i+1} : {v:.0%}')
        st.caption('Score qualitatif de l\'orange.')
    else:
        st.markdown(f'<div class="verdict">{tranche(0)}<b>? / 5</b>Remplissez le formulaire</div>',
                    unsafe_allow_html=True)
