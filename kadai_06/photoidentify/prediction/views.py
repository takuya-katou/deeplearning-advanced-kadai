from django.shortcuts import render
from .forms import ImageUploadForm
from django.conf import settings
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img
from tensorflow.keras.preprocessing.image import img_to_array
from io import BytesIO
import os
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.applications.vgg16 import decode_predictions
import base64

def predict(request):
    if request.method == 'GET':
        form = ImageUploadForm()
        return render(request, 'home.html', {'form': form})
    
    if request.method == 'POST':
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            img_raw = form.cleaned_data['image']
            
            img_raw.seek(0)
            img_base64 = base64.b64encode(img_raw.read()).decode('utf-8')
            # ----------------------------------------------

            img_raw.seek(0)
            img_file = BytesIO(img_raw.read())
            img = load_img(img_file, target_size=(224, 224))
            img_array = img_to_array(img)
            img_array = img_array.reshape((1, 224, 224, 3))
            img_array = preprocess_input(img_array)
            
            model_path = os.path.join(settings.BASE_DIR, 'prediction', 'models', 'vgg16.h5')
            model = load_model(model_path)
            result = model.predict(img_array)
            
            decoded_results = decode_predictions(result, top=5)[0]
            prediction = []
            for _, label, prob in decoded_results:
                prediction.append([label, round(prob * 100, 2)])
            
            return render(request, 'home.html', {
                'form': form, 
                'prediction': prediction, 
                'img_data': img_base64
            })
        else:
            form = ImageUploadForm()
            return render(request, 'home.html', {'form': form})