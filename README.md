# Iris Species Prediction API

Este proyecto implementa una API REST de producción utilizando **FastAPI** para servir predicciones de Machine Learning en tiempo real. La API utiliza un clasificador **Random Forest** entrenado con el conjunto de datos de flores Iris (de Scikit-learn) para identificar la especie de flor basándose en características físicas de los pétalos y sépalos.

---

## Arquitectura del Proyecto

El proyecto sigue una estructura limpia, modular y con una clara separación de responsabilidades:

```
ml-prediction-api/
├── app/
│   ├── api/
│   │   └── routes.py             # Rutas y controladores de endpoints (GET /, /health, POST /predict)
│   ├── models/
│   │   └── model.joblib          # Modelo y metadatos serializados con Joblib
│   ├── schemas/
│   │   └── prediction_schema.py  # Esquemas de validación de entrada/salida (Pydantic)
│   ├── services/
│   │   └── prediction_service.py # Lógica de negocio e inferencia con Numpy
│   ├── utils/
│   │   └── model_loader.py       # Utilidad para cargar y cachear el modelo (Singleton)
│   ├── config.py                 # Configuración del proyecto mediante variables de entorno
│   └── main.py                   # Inicializador de FastAPI y manejador de excepciones global
├── notebooks/                    # Análisis exploratorio y pruebas rápidas
├── training/
│   └── train_model.py            # Script independiente de entrenamiento y evaluación
├── tests/
│   └── test_api.py               # Conjunto de pruebas unitarias (Pytest y TestClient)
├── .env                          # Archivo de variables de entorno locales
├── .gitignore                    # Exclusiones de Git
├── Dockerfile                    # Dockerización del servicio
├── requirements.txt              # Dependencias del proyecto
└── README.md                     # Documentación principal del proyecto
```

---

## Modelo y Dataset

### Dataset utilizado
Se utiliza el **Iris Dataset** provisto por Scikit-learn. Consiste en 150 muestras de flores Iris pertenecientes a 3 especies (Setosa, Versicolor, Virginica).

### Variables de entrada (Features)
- `feature_1`: Largo del sépalo en cm (`sepal length (cm)`)
- `feature_2`: Ancho del sépalo en cm (`sepal width (cm)`)
- `feature_3`: Largo del pétalo en cm (`petal length (cm)`)
- `feature_4`: Ancho del pétalo en cm (`petal width (cm)`)

### Tipo de modelo
Se implementó un clasificador **Random Forest Classifier** (`RandomForestClassifier`) parametrizado con 100 estimadores.

### Métricas Obtenidas
El modelo se evalúa dividiendo los datos en un 80% para entrenamiento y 20% para pruebas, obteniendo los siguientes resultados:

| Métrica | Valor |
| --- | --- |
| **Accuracy (Exactitud)** | **0.9000 (90%)** |

**Informe de Clasificación:**
```
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        10
  versicolor       0.82      0.90      0.86        10
   virginica       0.89      0.80      0.84        10

    accuracy                           0.90        30
   macro avg       0.90      0.90      0.90        30
weighted avg       0.90      0.90      0.90        30
```

---

## Instalación y Configuración

### Prerrequisitos
- Python 3.8+ instalado en tu sistema.

### 1. Configurar el entorno virtual e instalar dependencias
```bash
# Crear entorno virtual
python3 -m venv venv

# Activar entorno virtual (Linux/macOS)
source venv/bin/activate

# Activar entorno virtual (Windows)
# venv\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt
```

---

## Entrenamiento del Modelo

El script de entrenamiento se ejecuta de forma independiente y genera el archivo serializado listo para producción:

```bash
python training/train_model.py
```

*Nota: Esto guardará el modelo entrenado y los metadatos de las clases de flores en `app/models/model.joblib`.*

---

## 🚀 Ejecución de la API

Inicia el servidor web local con Uvicorn en modo de recarga en caliente:

```bash
uvicorn app.main:app --reload
```

La API estará lista y accesible en:
- API Local: [http://localhost:8000](http://localhost:8000)
- Documentación Interactiva (Swagger): [http://localhost:8000/docs](http://localhost:8000/docs)
- Documentación Alternativa (Redoc): [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## Uso de Endpoints

### 1. Información General (`GET /`)
Retorna metadatos generales del estado de la API.

- **Request:**
  ```http
  GET / HTTP/1.1
  Host: localhost:8000
  ```
- **Response:**
  ```json
  {
    "project_name": "Iris Species Prediction API",
    "status": "ready",
    "version": "1.0.0",
    "description": "API REST profesional para realizar predicciones de la especie de flor Iris utilizando Machine Learning."
  }
  ```

### 2. Estado de Salud y Modelo (`GET /health`)
Permite monitorear el estado operativo y las métricas asociadas al modelo activo.

- **Request:**
  ```http
  GET /health HTTP/1.1
  Host: localhost:8000
  ```
- **Response:**
  ```json
  {
    "status": "healthy",
    "environment": "development",
    "model_info": {
      "loaded": true,
      "accuracy": 0.9,
      "features": [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)"
      ]
    }
  }
  ```

### 3. Predicción (`POST /predict`)
Recibe características numéricas y devuelve la especie de flor predicha.

- **Request:**
  ```http
  POST /predict HTTP/1.1
  Host: localhost:8000
  Content-Type: application/json

  {
    "feature_1": 5.1,
    "feature_2": 3.5,
    "feature_3": 1.4,
    "feature_4": 0.2
  }
  ```
- **Response:**
  ```json
  {
    "prediction": 0,
    "predicted_class": "setosa",
    "success": true
  }
  ```

- **Respuesta de Validación Incorrecta (e.g. campo faltante o fuera de límites):**
  ```json
  {
    "success": false,
    "error": "Validation Error",
    "details": [
      {
        "field": "body -> feature_4",
        "message": "Field required",
        "type": "missing"
      }
    ]
  }
  ```

---

## Pruebas Unitarias

Para correr las pruebas automáticas del sistema, ejecuta el siguiente comando:

```bash
PYTHONPATH=. pytest tests/
```

---

## Despliegue con Docker

Puedes contenedorizar la API para despliegues ágiles utilizando Docker:

```bash
# Construir la imagen de Docker (esto también entrena el modelo automáticamente en el build)
docker build -t ml-prediction-api .

# Correr el contenedor
docker run -d -p 8000:8000 --name ml-api-instance ml-prediction-api
```

La API estará expuesta en el puerto `8000` de tu host local.

---

## Tecnologías Utilizadas

- **FastAPI**: Framework web asíncrono de alto rendimiento para APIs REST.
- **Scikit-learn**: Librería robusta para entrenamiento de modelos de Machine Learning.
- **Pydantic**: Validación y tipado fuerte para requests y responses.
- **Joblib**: Serialización rápida de datos binarios y modelos de SciPy.
- **Pytest & HTTPX**: Testing unitario y simulación asíncrona de clientes HTTP.
- **Docker**: Empaquetado y portabilidad.

---

## 🚀 Posibles Mejoras Futuras

1. **Multimodelo**: Agregar soporte dinámico para cargar diferentes tipos de clasificadores (e.g. SVM, Logistic Regression, XGBoost) mediante un parámetro en el header de la petición.
2. **Base de Datos / Logs Históricos**: Implementar un logger para persistir las predicciones solicitadas (inputs y outputs) en una base de datos relacional (como PostgreSQL) para auditorías de drift o desvío de datos.
3. **Monitoreo con Prometheus/Grafana**: Integrar un endpoint de métricas Prometheus para monitorear la latencia de inferencia y la tasa de peticiones concurrentes en producción.
4. **Pipeline CI/CD**: Crear un pipeline de GitHub Actions para correr pruebas automatizadas, compilar la imagen Docker y subirla a un Container Registry (como AWS ECR o Docker Hub).
