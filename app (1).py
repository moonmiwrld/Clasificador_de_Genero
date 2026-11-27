import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Configuración de página
st.set_page_config(
    page_title="Detector de Género",
    page_icon="👤",
    layout="centered"
)

# Título y Descripción
st.title("👤 Clasificador de Género Facial")
st.write("Sube una foto de un rostro o usa tu cámara para clasificar si corresponde a rasgos de **Mujer** u **Hombre** utilizando el modelo personalizado de Red Neuronal Convolucional (CNN).")

# Función para cargar el modelo de manera eficiente
@st.cache_resource
def cargar_modelo():
    ruta_h5 = 'modelo_genero_kaggle.h5'
    if os.path.exists(ruta_h5):
        return tf.keras.models.load_model(ruta_h5)
    else:
        st.error(f"❌ No se encontró el archivo del modelo '{ruta_h5}'. Asegúrate de haberlo entrenado y colocado en el mismo directorio que app.py.")
        return None

model = cargar_modelo()

# Si el modelo cargó correctamente, mostramos la interfaz
if model is not in [None]:
    # Selección de Entrada
    opcion = st.radio("Selecciona método de entrada:", ("Subir Imagen (JPG/PNG)", "Usar Cámara Web"))
    
    imagen_original = None
    if opcion == "Subir Imagen (JPG/PNG)":
        archivo_subido = st.file_uploader("Elige una imagen...", type=["jpg", "jpeg", "png"])
        if archivo_subido is not None:
            imagen_original = Image.open(archivo_subido)
    else:
        captura_camara = st.camera_input("Toma una foto para clasificar")
        if captura_camara is not None:
            imagen_original = Image.open(captura_camara)

    # Procesar imagen y predecir
    if imagen_original is not None:
        st.image(imagen_original, caption="Imagen seleccionada", use_container_width=True)
        st.write("🧠 Procesando y analizando imagen...")

        try:
            # Preprocesar imagen para el modelo (150, 150)
            img = imagen_original.convert('RGB')
            img_resized = img.resize((150, 150))
            img_array = np.array(img_resized) / 255.0  # Normalización [0, 1]
            img_batch = np.expand_dims(img_array, axis=0)

            # Predicción
            prediccion = model.predict(img_batch)[0][0]
            
            # Mostrar Resultados
            col1, col2 = st.columns(2)
            with col1:
                st.metric(label="Clase Predicha", value="Mujer" if prediccion < 0.5 else "Hombre")
            with col2:
                confianza = (1 - prediccion) if prediccion < 0.5 else prediccion
                st.metric(label="Confianza", value=f"{confianza * 100:.2f}%")

            # Barra visual de probabilidad
            st.write("**Distribución de Probabilidades:**")
            st.progress(float(prediccion))  # 0.0 es Mujer estricta, 1.0 es Hombre estricto
            st.write(f"👩 Mujer: **{(1-prediccion)*100:.1f}%** | 👨 Hombre: **{prediccion*100:.1f}%**")
            
        except Exception as e:
            st.error(f"Ocurrió un error al procesar la imagen: {e}")
