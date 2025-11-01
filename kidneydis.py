import pandas as pd
import streamlit as st
import joblib
import warnings
warnings.filterwarnings('ignore')

data = pd.read_csv('chronic_kidney_disease (1).csv')

st.markdown("<h1 style='color: #114232; text-align: center; font-size: 60px; font-family: Monospace'>CHRONIC KIDNEY DISEASE PREDICTION APP</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='margin: -30px; color: #87A922; text-align: center; font-family: cursive'>Built by Habeeb_Ayobami</h4>", unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

st.image('images.jpeg')

# Add Project problem statement
st.markdown("<h2 style='color: #FF9800; text-align: center; font-family: montserrat'>Background Of Study</h2>", unsafe_allow_html=True)

st.markdown("<p>Chronic Kidney Disease (CKD) is a serious health condition that affects millions of people worldwide. Early detection and diagnosis are crucial for effective treatment and management. This application uses machine learning to predict the likelihood of a patient having CKD based on various medical parameters such as blood pressure, blood glucose levels, and other clinical indicators. By analyzing these factors, healthcare professionals can make more informed decisions and provide timely interventions to patients at risk.</p>", unsafe_allow_html=True)

st.sidebar.image('Basic_Ui__28186_29.jpg')

st.markdown("<br>", unsafe_allow_html=True)
st.divider()
st.header('Project Data')
st.dataframe(data, use_container_width=True)

# Sidebar inputs
Age = st.sidebar.number_input('Age of Patient', data['age'].min(), data['age'].max())
Blood_Pressure = st.sidebar.number_input('Blood Pressure', data['blood_pressure'].min(), data['blood_pressure'].max())
Specific_Gravity = st.sidebar.number_input('Specific Gravity', data['specific_gravity'].min(), data['specific_gravity'].max())
Albumin = st.sidebar.number_input('Albumin of Patient', data['albumin'].min(), data['albumin'].max())
Sugar = st.sidebar.number_input('Sugar in Blood', data['sugar'].min(), data['sugar'].max())
Blood_Glucose_Random = st.sidebar.number_input('Blood Glucose Random', data['blood_glucose_random'].min(), data['blood_glucose_random'].max())
Blood_Urea = st.sidebar.number_input('Blood Urea', data['blood_urea'].min(), data['blood_urea'].max())
Serum_Creatinine = st.sidebar.number_input('Serum Creatinine', data['serum_creatinine'].min(), data['serum_creatinine'].max())
Sodium = st.sidebar.number_input('Sodium Level', data['sodium'].min(), data['sodium'].max())
Pus_Cell_Clumps_Input = st.sidebar.selectbox('Pus Cell Clump', data['pus_cell_clumps'].unique())
Bacteria_Input = st.sidebar.selectbox('Bacteria in Blood', data['bacteria'].unique())
Hypertension_Input = st.sidebar.selectbox('Hypertension', data['hypertension'].unique())
Diabetes_Mellitus_Input = st.sidebar.selectbox('Diabetes Mellitus', data['diabetes_mellitus'].unique())
Coronary_Artery_Disease_Input = st.sidebar.selectbox('Coronary Artery Disease', data['coronary_artery_disease'].unique())
Appetite_Input = st.sidebar.selectbox('Appetite of Patient', data['appetite'].unique())
Peda_Edema_Input = st.sidebar.selectbox('Peda Edema', data['peda_edema'].unique())
Aanemia_Input = st.sidebar.selectbox('Aanemia Presence', data['aanemia'].unique())
Red_Blood_Cells_Input = st.sidebar.selectbox('Red Blood Cells', data['red_blood_cells'].unique())
Pus_Cell_Input = st.sidebar.selectbox('Pus Cell', data['pus_cell'].unique())
Potassium = st.sidebar.number_input('Potassium K', data['potassium'].min(), data['potassium'].max())
Haemoglobin = st.sidebar.number_input('Haemoglobin in Blood', data['haemoglobin'].min(), data['haemoglobin'].max())
Packed_Cell_Volume = st.sidebar.number_input('Packed Cell Volume', data['packed_cell_volume'].min(), data['packed_cell_volume'].max())
White_Blood_Cell_Count = st.sidebar.number_input('White Blood Cell Count', data['white_blood_cell_count'].min(), data['white_blood_cell_count'].max())
Red_Blood_Cell_Count = st.sidebar.number_input('Red Blood Cell Count', data['red_blood_cell_count'].min(), data['red_blood_cell_count'].max())

# Create user input dataframe
input_var = pd.DataFrame()
input_var['age'] = [Age]
input_var['blood_pressure'] = [Blood_Pressure]
input_var['specific_gravity'] = [Specific_Gravity]
input_var['albumin'] = [Albumin]
input_var['sugar'] = [Sugar]
input_var['blood_glucose_random'] = [Blood_Glucose_Random]
input_var['blood_urea'] = [Blood_Urea]
input_var['serum_creatinine'] = [Serum_Creatinine]
input_var['sodium'] = [Sodium]
input_var['pus_cell_clumps'] = [Pus_Cell_Clumps_Input]
input_var['bacteria'] = [Bacteria_Input]
input_var['hypertension'] = [Hypertension_Input]
input_var['diabetes_mellitus'] = [Diabetes_Mellitus_Input]
input_var['coronary_artery_disease'] = [Coronary_Artery_Disease_Input]
input_var['appetite'] = [Appetite_Input]
input_var['peda_edema'] = [Peda_Edema_Input]
input_var['aanemia'] = [Aanemia_Input]
input_var['red_blood_cells'] = [Red_Blood_Cells_Input]
input_var['pus_cell'] = [Pus_Cell_Input]
input_var['potassium'] = [Potassium]
input_var['haemoglobin'] = [Haemoglobin]
input_var['packed_cell_volume'] = [Packed_Cell_Volume]
input_var['white_blood_cell_count'] = [White_Blood_Cell_Count]
input_var['red_blood_cell_count'] = [Red_Blood_Cell_Count]

st.markdown("<br>", unsafe_allow_html=True)
st.divider()
st.subheader('User Input')
st.dataframe(input_var, use_container_width=True)

# Load encoders and scalers
aanemia_encoder = joblib.load('aanemia_encoder.pkl')
appetite_encoder = joblib.load('appetite_encoder.pkl')
bacteria_encoder = joblib.load('bacteria_encoder.pkl')
coronary_artery_disease_encoder = joblib.load('coronary_artery_disease_encoder.pkl')
diabetes_mellitus_encoder = joblib.load('diabetes_mellitus_encoder.pkl')
hypertension_encoder = joblib.load('hypertension_encoder.pkl')
peda_edema_encoder = joblib.load('peda_edema_encoder.pkl')
pus_cell_clumps_encoder = joblib.load('pus_cell_clumps_encoder.pkl')
pus_cell_encoder = joblib.load('pus_cell_encoder.pkl')
red_blood_cells_encoder = joblib.load('red_blood_cells_encoder.pkl')
white_blood_cell_count_scaler = joblib.load('white_blood_cell_count_scaler.pkl')

# Transform the user input with the imported encoders and scalers
input_var['aanemia'] = aanemia_encoder.transform(input_var[['aanemia']])
input_var['appetite'] = appetite_encoder.transform(input_var[['appetite']])
input_var['bacteria'] = bacteria_encoder.transform(input_var[['bacteria']])
input_var['coronary_artery_disease'] = coronary_artery_disease_encoder.transform(input_var[['coronary_artery_disease']])
input_var['diabetes_mellitus'] = diabetes_mellitus_encoder.transform(input_var[['diabetes_mellitus']])
input_var['hypertension'] = hypertension_encoder.transform(input_var[['hypertension']])
input_var['peda_edema'] = peda_edema_encoder.transform(input_var[['peda_edema']])
input_var['pus_cell_clumps'] = pus_cell_clumps_encoder.transform(input_var[['pus_cell_clumps']])
input_var['pus_cell'] = pus_cell_encoder.transform(input_var[['pus_cell']])
input_var['red_blood_cells'] = red_blood_cells_encoder.transform(input_var[['red_blood_cells']])
input_var['white_blood_cell_count'] = white_blood_cell_count_scaler.transform(input_var[['white_blood_cell_count']])



# Load model
model = joblib.load('kidneydisease_model.pkl')

# Reorder columns to match the model's expected feature order
input_var = input_var[model.feature_names_in_]


# Make prediction
predict = model.predict(input_var)

if st.button('Test for Chronic Kidney Disease'):
    if predict[0] == 0:
        st.success(f"Good News! You tested negative for CKD.")
    else:
        st.error(f"Warning: You tested positive for CKD. Please consult a healthcare professional.")