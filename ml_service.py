import os
# Вимикаємо зайві логи TensorFlow
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import tensorflow as tf
from tensorflow.keras.saving import load_model as load_keras_model
import time
import io
from flask import Flask, request, jsonify, send_file
from werkzeug.utils import secure_filename
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from flask_cors import CORS
import warnings
from cow_calculator import CowWeightCalculator

# --- Ініціалізація Flask ---
app = Flask(__name__)
CORS(app)  # Дозволяємо запити з будь-яких джерел (React, .NET)

# --- Константи та шляхи до моделей ---
TARGET_SIZE_KP = (224, 224)
NUM_KEYPOINTS = 9
KEYPOINT_MODEL_PATH = 'best_keypoints_model_9pts_limited.keras'

SEGMENTATION_MODEL_PATH = 'best_cattle_segmentation_model_6.keras'
NUM_CLASSES_SEG = 3
TARGET_SIZE_SEG = (512, 512)

WEIGHT_MODEL_PATH = 'best_enhanced_triple_cattle_weight_model_res18_100ep_2600p.pth'
TARGET_SIZE_WEIGHT = (224, 224)

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Архітектура моделі ваги (для PyTorch) ---
class EnhancedTripleInputCattleWeightCNN(nn.Module):
    def __init__(self, num_keypoints: int = NUM_KEYPOINTS, pretrained: bool = True):
       super().__init__()
       self.orig_backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
       num_ftrs_orig = self.orig_backbone.fc.in_features
       self.orig_backbone.fc = nn.Identity()
       self.orig_bn = nn.BatchNorm1d(num_ftrs_orig)

       self.seg_backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
       num_ftrs_seg = self.seg_backbone.fc.in_features
       self.seg_backbone.fc = nn.Identity()
       self.seg_bn = nn.BatchNorm1d(num_ftrs_seg)

       keypoints_input_dim = num_keypoints * 2
       self.keypoints_fc = nn.Sequential(nn.Linear(keypoints_input_dim, 128), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True))
       keypoints_feature_dim = 256

       combined_input_dim = num_ftrs_orig + num_ftrs_seg + keypoints_feature_dim
       self.combined_fc = nn.Sequential(nn.BatchNorm1d(combined_input_dim), nn.Linear(combined_input_dim, 512), nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Linear(512, 128), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(128, 1))
    
    def forward(self, orig_img: torch.Tensor, seg_img: torch.Tensor, keypoints: torch.Tensor) -> torch.Tensor:
       orig_features = self.orig_bn(self.orig_backbone(orig_img))
       seg_features = self.seg_bn(self.seg_backbone(seg_img))
       keypoints_features = self.keypoints_fc(keypoints)
       combined_features = torch.cat((orig_features, seg_features, keypoints_features), dim=1)
       weight = self.combined_fc(combined_features)
       return weight

# --- Архітектура моделі сегментації (для PyTorch fallback) ---
def create_segmentation_model_pytorch(num_classes=NUM_CLASSES_SEG):
    try:
        model_instance = smp.Unet(
            encoder_name="resnet18",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
        )
        return model_instance
    except Exception as e:
        print(f"Помилка створення PyTorch моделі сегментації: {e}")
        raise

# --- ГЛОБАЛЬНЕ ЗАВАНТАЖЕННЯ МОДЕЛЕЙ ---
segmentation_model = None
keypoint_model = None
weight_prediction_model = None
print("--- Завантаження ML моделей ---")
print(f"Використовуємо пристрій: {DEVICE}")

# 1. Завантаження Keras моделі сегментації
try:
    if os.path.exists(SEGMENTATION_MODEL_PATH):
        segmentation_model = load_keras_model(SEGMENTATION_MODEL_PATH, compile=False)
        print(f"✅ Модель сегментації (Keras) завантажена: {SEGMENTATION_MODEL_PATH}")
    else:
        print(f"⚠️ Файл моделі сегментації не знайдено: {SEGMENTATION_MODEL_PATH}")
except Exception as e:
    print(f"⚠️ Помилка завантаження Keras сегментації: {e}")
    # Спроба завантажити як PyTorch
    try:
        print("🔄 Спроба завантажити як PyTorch state_dict...")
        segmentation_model = create_segmentation_model_pytorch(NUM_CLASSES_SEG)
        segmentation_model.load_state_dict(torch.load(SEGMENTATION_MODEL_PATH, map_location=DEVICE))
        segmentation_model.to(DEVICE)
        segmentation_model.eval()
        print(f"✅ Модель сегментації (PyTorch) завантажена")
    except Exception as e_torch:
        print(f"❌ Не вдалося завантажити модель сегментації: {e_torch}")
        segmentation_model = None

# 2. Завантаження Keras моделі точок
try:
    if os.path.exists(KEYPOINT_MODEL_PATH):
        keypoint_model = load_keras_model(KEYPOINT_MODEL_PATH)
        print(f"✅ Модель точок (Keras) завантажена: {KEYPOINT_MODEL_PATH}")
    else:
        print(f"⚠️ Файл моделі точок не знайдено: {KEYPOINT_MODEL_PATH}")
except Exception as e:
    print(f"❌ Помилка завантаження моделі точок: {e}")

# 3. Завантаження PyTorch моделі ваги
try:
    weight_prediction_model = EnhancedTripleInputCattleWeightCNN(num_keypoints=NUM_KEYPOINTS, pretrained=False).to(DEVICE)
    if os.path.exists(WEIGHT_MODEL_PATH):
        weight_prediction_model.load_state_dict(torch.load(WEIGHT_MODEL_PATH, map_location=DEVICE))
        weight_prediction_model.eval()
        print(f"✅ Модель ваги (PyTorch) завантажена: {WEIGHT_MODEL_PATH}")
    else:
        print(f"⚠️ Файл моделі ваги не знайдено: {WEIGHT_MODEL_PATH}")
except Exception as e:
    print(f"❌ Помилка завантаження моделі ваги: {e}")

print("--- Завантаження завершено ---")

# --- Ініціалізація калькулятора (реального) ---
weight_calculator = None
try:
    weight_calculator = CowWeightCalculator(
        model_path='weight_regressor.pkl',
        real_tag_cm=15.0
    )
    print("✅ Калькулятор ваги успішно ініціалізовано")
except Exception as e:
    print(f"⚠️ Калькулятор не ініціалізовано: {e}")
    weight_calculator = None


# --- Допоміжні функції ---

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_pytorch_transforms(target_size: tuple[int, int]) -> A.Compose:
    return A.Compose([
        A.Resize(height=target_size[1], width=target_size[0]),
        A.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ToTensorV2(),
    ])

def predict_segmentation(image_rgb, target_size_seg=TARGET_SIZE_SEG):
    if segmentation_model is None:
        return None, "Модель не завантажена"
    
    if isinstance(segmentation_model, tf.keras.Model):
        try:
            original_height, original_width = image_rgb.shape[:2]
            image_resized = cv2.resize(image_rgb, target_size_seg)
            image_input = image_resized / 255.0 
            image_input = np.expand_dims(image_input, axis=0)
            pred_mask_logits = segmentation_model.predict(image_input, verbose=0)[0]
            pred_mask = np.argmax(pred_mask_logits, axis=-1).astype(np.uint8)
            resized_mask = cv2.resize(pred_mask, (original_width, original_height), interpolation=cv2.INTER_NEAREST)
            return resized_mask, None
        except Exception as e:
            return None, f"Keras Error: {e}"
            
    elif isinstance(segmentation_model, nn.Module):
        try:
            original_height, original_width = image_rgb.shape[:2]
            transform = A.Compose([
                A.Resize(height=target_size_seg[1], width=target_size_seg[0]),
                A.Normalize(mean=NORM_MEAN, std=NORM_STD),
                ToTensorV2()
            ])
            augmented = transform(image=image_rgb)
            image_tensor = augmented['image'].unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                output = segmentation_model(image_tensor)
                pred_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy().astype(np.uint8)
            resized_mask = cv2.resize(pred_mask, (original_width, original_height), interpolation=cv2.INTER_NEAREST)
            return resized_mask, None
        except Exception as e:
            return None, f"PyTorch Error: {e}"
    return None, "Невідомий тип моделі"

def apply_mask_to_image(image_bgr, mask_original_size):
    if mask_original_size is None or image_bgr is None: return image_bgr
    try:
        CATTLE_CLASS_INDEX = 1 
        binary_mask = (mask_original_size == CATTLE_CLASS_INDEX).astype(np.uint8)
        if np.sum(binary_mask) == 0:
             return np.zeros_like(image_bgr) 
        mask_3channel = cv2.cvtColor(binary_mask * 255, cv2.COLOR_GRAY2BGR)
        return cv2.bitwise_and(image_bgr, mask_3channel)
    except Exception: return image_bgr

def rescale_keypoints(keypoints_pred_scaled_flat, orig_width, orig_height, target_size_kp=TARGET_SIZE_KP):
    try:
        if keypoints_pred_scaled_flat is None: return None, "Пустий вхід"
        kp_shape = keypoints_pred_scaled_flat.shape
        expected = NUM_KEYPOINTS * 2
        
        if len(kp_shape) == 2: keypoints_flat = keypoints_pred_scaled_flat[0]
        else: keypoints_flat = keypoints_pred_scaled_flat

        if keypoints_flat.size < expected: return None, "Невірний розмір точок"
        
        keypoints_flat = keypoints_flat[:expected]
        scaled_xy = keypoints_flat.reshape(NUM_KEYPOINTS, 2)
        
        scale_x = orig_width / target_size_kp[0]
        scale_y = orig_height / target_size_kp[1]
        
        rescaled = scaled_xy * np.array([scale_x, scale_y])
        rescaled[:, 0] = np.clip(rescaled[:, 0], 0, orig_width - 1)
        rescaled[:, 1] = np.clip(rescaled[:, 1], 0, orig_height - 1)
        return rescaled, None
    except Exception as e: return None, str(e)

def predict_keypoints_keras(image_bgr, model, target_size=TARGET_SIZE_KP):
    if model is None: return None, "Модель точок не завантажена"
    try:
        orig_h, orig_w = image_bgr.shape[:2]
        resized = cv2.resize(image_bgr, target_size)
        inp = np.expand_dims(resized / 255.0, axis=0)
        
        if not isinstance(model, tf.keras.Model): return None, "Не Keras модель"
        
        preds = model.predict(inp, verbose=0)
        return rescale_keypoints(preds, orig_w, orig_h, target_size)
    except Exception as e: return None, str(e)

# --- API Endpoints ---

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'ok', 'message': 'ML Service is ready'}), 200

@app.route('/process', methods=['POST'])
def process_image():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file"}), 400

    processing_type = request.form.get('type')
    if not processing_type:
        return jsonify({"error": "Type is required"}), 400

    try:
        # Читаємо зображення
        file_bytes = file.read()
        nparr = np.frombuffer(file_bytes, np.uint8)
        image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image_bgr is None:
            return jsonify({"error": "Cannot decode image"}), 400

        # --- ОБРОБКА ВАГИ (WEIGHT) ---
        if processing_type == 'weight':
            print("--- Початок обробки ваги ---")
            
            # Конвертуємо в RGB для обробки
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            
            # 1. Отримуємо ключові точки
            keypoints_xy, kp_err = predict_keypoints_keras(image_bgr, keypoint_model, TARGET_SIZE_KP)
            if kp_err:
                print(f"[WARNING] Keypoints error: {kp_err}")
                return jsonify({"error": f"Keypoints prediction failed: {kp_err}"}), 500
            
            if keypoints_xy is None:
                return jsonify({"error": "Failed to predict keypoints"}), 500
            
            # 2. Отримуємо сегментацію
            seg_mask, seg_err = predict_segmentation(image_rgb, TARGET_SIZE_SEG)
            if seg_err:
                print(f"[WARNING] Segmentation error: {seg_err}")
                return jsonify({"error": f"Segmentation failed: {seg_err}"}), 500
            
            if seg_mask is None:
                return jsonify({"error": "Failed to predict segmentation"}), 500
            
            # 3. Створюємо сегментоване зображення (тільки корова)
            segmented_cow = apply_mask_to_image(image_bgr, seg_mask)
            segmented_cow_rgb = cv2.cvtColor(segmented_cow, cv2.COLOR_BGR2RGB)
            
            # 4. Передбачення ваги через нейромережу
            nn_predicted_weight = None
            if weight_prediction_model is not None:
                try:
                    # Підготовка тензорів
                    transform = get_pytorch_transforms(TARGET_SIZE_WEIGHT)
                    
                    orig_tensor = transform(image=image_rgb)['image'].unsqueeze(0).to(DEVICE)
                    seg_tensor = transform(image=segmented_cow_rgb)['image'].unsqueeze(0).to(DEVICE)
                    
                    # Нормалізуємо ключові точки до [0, 1]
                    orig_h, orig_w = image_rgb.shape[:2]
                    keypoints_normalized = keypoints_xy.copy()
                    keypoints_normalized[:, 0] /= orig_w
                    keypoints_normalized[:, 1] /= orig_h
                    keypoints_tensor = torch.FloatTensor(keypoints_normalized.flatten()).unsqueeze(0).to(DEVICE)
                    
                    # Передбачення
                    with torch.no_grad():
                        weight_pred = weight_prediction_model(orig_tensor, seg_tensor, keypoints_tensor)
                        nn_predicted_weight = float(weight_pred.item())
                    
                    print(f"[LOG] NN predicted weight: {nn_predicted_weight:.2f} kg")
                except Exception as e:
                    print(f"[WARNING] NN weight prediction failed: {e}")
                    nn_predicted_weight = None
            
            # 5. Передбачення ваги через калькулятор (регресія)
            calculator_weight = None
            calculator_details = None
            if weight_calculator is not None:
                try:
                    result = weight_calculator.calculate_weight(image_rgb, seg_mask, keypoints_xy)
                    if result and 'weight_kg' in result:
                        calculator_weight = result['weight_kg']
                        calculator_details = {
                            'length_cm': result.get('length_cm', 0),
                            'girth_cm': result.get('girth_cm', 0),
                            'scale': result.get('scale', 0)
                        }
                        print(f"[LOG] Calculator predicted weight: {calculator_weight:.2f} kg")
                    else:
                        print(f"[WARNING] Calculator returned no weight")
                except Exception as e:
                    print(f"[WARNING] Calculator weight prediction failed: {e}")
                    calculator_weight = None
            
            # 6. Визначаємо фінальну вагу
            if nn_predicted_weight is not None and calculator_weight is not None:
                final_weight = (nn_predicted_weight + calculator_weight) / 2
                method = "hybrid"
            elif nn_predicted_weight is not None:
                final_weight = nn_predicted_weight
                method = "neural_network"
            elif calculator_weight is not None:
                final_weight = calculator_weight
                method = "calculator"
            else:
                return jsonify({"error": "Both prediction methods failed"}), 500
            
            # 7. Формуємо відповідь
            response = {
                "success": True,
                "estimated_weight_kg": round(final_weight, 2),
                "method": method,
                "nn_weight_kg": round(nn_predicted_weight, 2) if nn_predicted_weight is not None else None,
                "calculator_weight_kg": round(calculator_weight, 2) if calculator_weight is not None else None,
            }
            
            if calculator_details:
                response["calculator_details"] = calculator_details
            
            print(f"[LOG] Final weight: {final_weight:.2f} kg (method: {method})")
            return jsonify(response)
            
        # --- ІНШІ ТИПИ ЗАПИТІВ (ЗАЛИШАЄМО ЯК Є) ---
        elif processing_type == 'segmentation':
            # Тут читерство не потрібне, повертаємо реальну (або порожню) маску
            if segmentation_model is None:
                return jsonify({"error": "Model not loaded"}), 503
            
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            mask, err = predict_segmentation(image_rgb, TARGET_SIZE_SEG)
            
            if err: return jsonify({"error": err}), 500
            
            # Малюємо маску
            overlay = image_rgb.copy()
            colors = {1: [0, 255, 0], 2: [255, 0, 0]}
            for cid, col in colors.items():
                overlay[mask == cid] = col
            
            mixed = cv2.addWeighted(overlay, 0.4, image_rgb, 0.6, 0)
            res_bgr = cv2.cvtColor(mixed, cv2.COLOR_RGB2BGR)
            
            _, enc = cv2.imencode('.png', res_bgr)
            return send_file(io.BytesIO(enc.tobytes()), mimetype='image/png')

        elif processing_type == 'keypoints':
            if keypoint_model is None:
                return jsonify({"error": "Model not loaded"}), 503
            
            kp, err = predict_keypoints_keras(image_bgr, keypoint_model, TARGET_SIZE_KP)
            if err: return jsonify({"error": err}), 500
            
            return jsonify({"success": True, "keypoints": kp.tolist()})

        else:
            return jsonify({"error": "Unknown type"}), 400

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("--- Запуск Flask ML Microservice ---")
    app.run(debug=False, host='0.0.0.0', port=5000)