# cheese

API que clasifica fotos de quesos con un modelo de Keras. Proyecto académico (UTEC Tulancingo, 2021), sin mantenimiento.

## Cómo funciona

`cheese_api/app.py` es una aplicación [web.py](https://webpy.org/) con una sola ruta:

- `GET /upload` muestra un formulario para subir una imagen.
- `POST /upload` guarda la imagen, la ajusta a 224×224, la pasa por el modelo `static/model/keras_model.h5` y responde con el nombre del queso si alguna clase supera 0.60 de probabilidad; si no, responde `not recogniced`.

Clases del modelo (`static/model/labels.txt`): gouda, mozzarella, parmesano, cheddar, emmental, brie, queso azul, roquefort, mascarpone y feta.

## Ejecutar

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install web.py tensorflow "pillow<10" numpy
cd cheese_api
mkdir -p static/src
python3 app.py 127.0.0.1:8080
```

Abre `http://127.0.0.1:8080/upload`.

## Antes de ejecutarlo

- `app.py` usa rutas absolutas del entorno donde se desarrolló (`/workspace/cheese/cheese_api/...`). Cámbialas por las de tu copia, tanto la carpeta de subida (`static/src`) como la del modelo.
- Usa `Image.ANTIALIAS`, eliminado en Pillow 10; por eso el bloque de arriba instala una versión anterior.
- El modelo se guardó con el TensorFlow de 2021 y puede no cargar en versiones recientes.
- El nombre del archivo subido se usa tal cual para guardarlo. Úsalo solo en local.
