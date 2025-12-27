import cv2
import numpy as np
import pandas as pd
import json
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ==================== НАСТРОЙКИ ====================
import cv2
import numpy as np
import pandas as pd
import json
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ==================== НАСТРОЙКИ ====================
IMAGES_DIR = Path(r"D:\Kaggle\archive\www.acmeai.tech Dataset - BMGF-LivestockWeight-CV\Vector\B3\Side\data\images")
CSV_FILE = Path(r"cow_weight_data_example.csv")  # Если в текущей папке
JSON_FILE = Path(r"Model_Training_Workspace\COCO_Side_example_keypoints.json")  # Измени путь!

SEGMENTATION_MODEL_PATH = Path(r"best_cattle_segmentation_model_6.keras")
REAL_TAG_CM = 15.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# ==================== ФУНКЦИИ ====================

def create_segmentation_model(num_classes=3):
    """Создаёт модель сегментации"""
    model = smp.Unet(
        encoder_name="resnet18",
        encoder_weights="imagenet",
        in_channels=3,
        classes=num_classes,
    )
    return model

def get_scale_from_segmentation(image_path, model, device, tag_class_id=2):
    """
    Находит метку через модель сегментации и возвращает масштаб
    
    tag_class_id: ID класса метки (2 = sticker)
    """
    try:
        # 1. Загрузка изображения
        image = cv2.imread(str(image_path))
        if image is None:
            return None
        
        orig_height, orig_width = image.shape[:2]
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 2. Препроцессинг
        transform = A.Compose([
            A.Resize(height=512, width=512),
            A.Normalize(mean=NORM_MEAN, std=NORM_STD),
            ToTensorV2(),
        ])
        
        transformed = transform(image=image_rgb)
        image_tensor = transformed['image'].unsqueeze(0).to(device)
        
        # 3. Предсказание маски
        with torch.no_grad():
            output_logits = model(image_tensor)
        
        pred_mask = torch.argmax(output_logits, dim=1).squeeze().cpu().numpy().astype(np.uint8)
        
        # 4. Ресайз к оригинальному размеру
        pred_mask_resized = cv2.resize(pred_mask, (orig_width, orig_height), interpolation=cv2.INTER_NEAREST)
        
        # 5. Извлечь метку (класс 2)
        tag_mask = (pred_mask_resized == tag_class_id).astype(np.uint8) * 255
        
        if np.sum(tag_mask) == 0:
            return None  # Метка не найдена
        
        # 6. Найти контуры метки
        contours, _ = cv2.findContours(tag_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return None
        
        # 7. Самый большой контур
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        if area < 50:
            return None
        
        # 8. Диаметр круга
        (_, _), radius = cv2.minEnclosingCircle(largest_contour)
        diameter_px = radius * 2
        
        if diameter_px > 0:
            scale = REAL_TAG_CM / diameter_px
            return scale
        
        return None
        
    except Exception as e:
        print(f"Ошибка сегментации для {image_path}: {e}")
        return None

# ==================== ОСНОВНОЙ КОД ====================

def main():
    print("="*70)
    print("ОБУЧЕНИЕ РЕГРЕССИИ (С ИСПОЛЬЗОВАНИЕМ СЕГМЕНТАЦИИ)")
    print("="*70)
    
    # Проверка файлов
    print("\n[Проверка файлов]")
    if not IMAGES_DIR.is_dir():
        print(f"❌ Папка с изображениями не найдена: {IMAGES_DIR}")
        return
    print(f"✅ Папка с изображениями: {IMAGES_DIR}")
    
    if not CSV_FILE.is_file():
        print(f"❌ CSV файл не найден: {CSV_FILE}")
        return
    print(f"✅ CSV файл: {CSV_FILE}")
    
    if not JSON_FILE.is_file():
        print(f"❌ JSON файл не найден: {JSON_FILE}")
        return
    print(f"✅ JSON файл: {JSON_FILE}")
    
    if not SEGMENTATION_MODEL_PATH.is_file():
        print(f"❌ Модель сегментации не найдена: {SEGMENTATION_MODEL_PATH}")
        return
    print(f"✅ Модель сегментации: {SEGMENTATION_MODEL_PATH}")
    
    # Загрузка модели сегментации
    print("\n[Загрузка модели сегментации]")
    seg_model = create_segmentation_model(num_classes=3)
    seg_model.load_state_dict(torch.load(SEGMENTATION_MODEL_PATH, map_location=DEVICE))
    seg_model.to(DEVICE)
    seg_model.eval()
    print("✅ Модель сегментации загружена")
    
    # 1. Загрузка CSV
    print("\n[1/4] Загрузка CSV с весами...")
    df = pd.read_csv(CSV_FILE)
    df = df.dropna(subset=['weight', 'filename'])
    df = df[df['weight'] > 0]
    print(f"✅ Загружено {len(df)} записей из CSV")
    
    # 2. Загрузка JSON
    print("\n[2/4] Загрузка JSON с keypoints...")
    with open(JSON_FILE, 'r') as f:
        coco_data = json.load(f)
    
    image_id_to_filename = {img['id']: img['file_name'] for img in coco_data['images']}
    keypoints_dict = {}
    
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        if img_id in image_id_to_filename:
            filename = image_id_to_filename[img_id]
            kpts = ann['keypoints']
            kpts_xy = []
            for i in range(0, len(kpts), 3):
                kpts_xy.append([kpts[i], kpts[i+1]])
            keypoints_dict[filename] = np.array(kpts_xy)
    
    print(f"✅ Загружено keypoints для {len(keypoints_dict)} изображений")
    
    # 3. Обработка изображений
    print("\n[3/4] Обработка изображений с использованием СЕГМЕНТАЦИИ...")
    print("Это займёт несколько минут...")
    
    data_rows = []
    failed = {
        'no_keypoints': 0,
        'no_file': 0,
        'no_tag_in_segmentation': 0,
        'calculation_error': 0
    }
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Обработка"):
        filename = row['filename']
        weight = row['weight']
        
        if filename not in keypoints_dict:
            failed['no_keypoints'] += 1
            continue
        
        img_path = IMAGES_DIR / filename
        if not img_path.is_file():
            failed['no_file'] += 1
            continue
        
        # Получение масштаба через СЕГМЕНТАЦИЮ
        scale = get_scale_from_segmentation(img_path, seg_model, DEVICE, tag_class_id=2)
        if scale is None or scale <= 0:
            failed['no_tag_in_segmentation'] += 1
            continue
        
        kpts = keypoints_dict[filename]
        if len(kpts) < 5:
            failed['no_keypoints'] += 1
            continue
        
        try:
            p_pinbone = kpts[1]
            p_shoulder = kpts[2]
            length_px = np.linalg.norm(p_pinbone - p_shoulder)
            
            p_girth_bot = kpts[3]
            p_girth_top = kpts[4]
            depth_px = np.linalg.norm(p_girth_bot - p_girth_top)
            
            if length_px == 0 or depth_px == 0:
                failed['calculation_error'] += 1
                continue
            
            length_cm = length_px * scale
            depth_cm = depth_px * scale
            girth_cm = depth_cm * 2.5
            
            if length_cm < 50 or length_cm > 300 or girth_cm < 50 or girth_cm > 300:
                failed['calculation_error'] += 1
                continue
            
            volume_proxy = length_cm * (girth_cm ** 2)
            
            data_rows.append({
                'filename': filename,
                'volume_proxy': volume_proxy,
                'length_cm': length_cm,
                'girth_cm': girth_cm,
                'weight_kg': weight
            })
            
        except Exception as e:
            failed['calculation_error'] += 1
            continue
    
    print(f"\n✅ Успешно обработано: {len(data_rows)} изображений")
    print(f"\nПропущено:")
    for key, val in failed.items():
        print(f"  - {key}: {val}")
    
    if len(data_rows) < 20:
        print("\n❌ ОШИБКА: Недостаточно данных для обучения!")
        return
    
    # 4. Обучение регрессии
    print("\n[4/4] Обучение модели регрессии...")
    
    dataset = pd.DataFrame(data_rows)
    
    print("\nСтатистика датасета:")
    print(dataset[['length_cm', 'girth_cm', 'weight_kg']].describe())
    
    X = dataset[['volume_proxy', 'length_cm', 'girth_cm']].values
    y = dataset['weight_kg'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    reg_model = Ridge(alpha=1.0)
    reg_model.fit(X_train, y_train)
    
    y_pred_test = reg_model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    r2 = r2_score(y_test, y_pred_test)
    
    print("\n" + "="*70)
    print("РЕЗУЛЬТАТЫ")
    print("="*70)
    print(f"\nТестовая выборка:")
    print(f"  MAE:  {mae:.2f} kg")
    print(f"  RMSE: {rmse:.2f} kg")
    print(f"  R²:   {r2:.4f}")
    
    # Сохранение
    joblib.dump(reg_model, 'weight_regressor.pkl')
    print("\n✅ Модель сохранена: weight_regressor.pkl")
    
    dataset.to_csv('regression_dataset.csv', index=False)
    print("✅ Датасет сохранён: regression_dataset.csv")
    
    # График
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred_test, alpha=0.6, edgecolor='k')
    min_val = min(y_test.min(), y_pred_test.min())
    max_val = max(y_test.max(), y_pred_test.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    plt.xlabel('Actual Weight (kg)')
    plt.ylabel('Predicted Weight (kg)')
    plt.title(f'Regression (Segmentation): MAE={mae:.1f} kg, R²={r2:.3f}')
    plt.grid(True, alpha=0.3)
    plt.savefig('regression_results.png', dpi=150)
    print("✅ График сохранён: regression_results.png")
    plt.show()
    
    print("\n" + "="*70)
    print("ГОТОВО! Использовалась СЕГМЕНТАЦИЯ для поиска метки!")
    print("="*70)

if __name__ == "__main__":
    main()
SEGMENTATION_MODEL_PATH = Path(r"best_cattle_segmentation_model_6.keras")
REAL_TAG_CM = 15.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# ==================== ФУНКЦИИ ====================

def create_segmentation_model(num_classes=3):
    """Создаёт модель сегментации"""
    model = smp.Unet(
        encoder_name="resnet18",
        encoder_weights="imagenet",
        in_channels=3,
        classes=num_classes,
    )
    return model

def get_scale_from_segmentation(image_path, model, device, tag_class_id=2):
    """
    Находит метку через модель сегментации и возвращает масштаб
    
    tag_class_id: ID класса метки (2 = sticker)
    """
    try:
        # 1. Загрузка изображения
        image = cv2.imread(str(image_path))
        if image is None:
            return None
        
        orig_height, orig_width = image.shape[:2]
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 2. Препроцессинг
        transform = A.Compose([
            A.Resize(height=512, width=512),
            A.Normalize(mean=NORM_MEAN, std=NORM_STD),
            ToTensorV2(),
        ])
        
        transformed = transform(image=image_rgb)
        image_tensor = transformed['image'].unsqueeze(0).to(device)
        
        # 3. Предсказание маски
        with torch.no_grad():
            output_logits = model(image_tensor)
        
        pred_mask = torch.argmax(output_logits, dim=1).squeeze().cpu().numpy().astype(np.uint8)
        
        # 4. Ресайз к оригинальному размеру
        pred_mask_resized = cv2.resize(pred_mask, (orig_width, orig_height), interpolation=cv2.INTER_NEAREST)
        
        # 5. Извлечь метку (класс 2)
        tag_mask = (pred_mask_resized == tag_class_id).astype(np.uint8) * 255
        
        if np.sum(tag_mask) == 0:
            return None  # Метка не найдена
        
        # 6. Найти контуры метки
        contours, _ = cv2.findContours(tag_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return None
        
        # 7. Самый большой контур
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        if area < 50:
            return None
        
        # 8. Диаметр круга
        (_, _), radius = cv2.minEnclosingCircle(largest_contour)
        diameter_px = radius * 2
        
        if diameter_px > 0:
            scale = REAL_TAG_CM / diameter_px
            return scale
        
        return None
        
    except Exception as e:
        print(f"Ошибка сегментации для {image_path}: {e}")
        return None

# ==================== ОСНОВНОЙ КОД ====================

def main():
    print("="*70)
    print("ОБУЧЕНИЕ РЕГРЕССИИ (С ИСПОЛЬЗОВАНИЕМ СЕГМЕНТАЦИИ)")
    print("="*70)
    
    # Проверка файлов
    print("\n[Проверка файлов]")
    if not IMAGES_DIR.is_dir():
        print(f"❌ Папка с изображениями не найдена: {IMAGES_DIR}")
        return
    print(f"✅ Папка с изображениями: {IMAGES_DIR}")
    
    if not CSV_FILE.is_file():
        print(f"❌ CSV файл не найден: {CSV_FILE}")
        return
    print(f"✅ CSV файл: {CSV_FILE}")
    
    if not JSON_FILE.is_file():
        print(f"❌ JSON файл не найден: {JSON_FILE}")
        return
    print(f"✅ JSON файл: {JSON_FILE}")
    
    if not SEGMENTATION_MODEL_PATH.is_file():
        print(f"❌ Модель сегментации не найдена: {SEGMENTATION_MODEL_PATH}")
        return
    print(f"✅ Модель сегментации: {SEGMENTATION_MODEL_PATH}")
    
    # Загрузка модели сегментации
    print("\n[Загрузка модели сегментации]")
    seg_model = create_segmentation_model(num_classes=3)
    seg_model.load_state_dict(torch.load(SEGMENTATION_MODEL_PATH, map_location=DEVICE))
    seg_model.to(DEVICE)
    seg_model.eval()
    print("✅ Модель сегментации загружена")
    
    # 1. Загрузка CSV
    print("\n[1/4] Загрузка CSV с весами...")
    df = pd.read_csv(CSV_FILE)
    df = df.dropna(subset=['weight', 'filename'])
    df = df[df['weight'] > 0]
    print(f"✅ Загружено {len(df)} записей из CSV")
    
    # 2. Загрузка JSON
    print("\n[2/4] Загрузка JSON с keypoints...")
    with open(JSON_FILE, 'r') as f:
        coco_data = json.load(f)
    
    image_id_to_filename = {img['id']: img['file_name'] for img in coco_data['images']}
    keypoints_dict = {}
    
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        if img_id in image_id_to_filename:
            filename = image_id_to_filename[img_id]
            kpts = ann['keypoints']
            kpts_xy = []
            for i in range(0, len(kpts), 3):
                kpts_xy.append([kpts[i], kpts[i+1]])
            keypoints_dict[filename] = np.array(kpts_xy)
    
    print(f"✅ Загружено keypoints для {len(keypoints_dict)} изображений")
    
    # 3. Обработка изображений
    print("\n[3/4] Обработка изображений с использованием СЕГМЕНТАЦИИ...")
    print("Это займёт несколько минут...")
    
    data_rows = []
    failed = {
        'no_keypoints': 0,
        'no_file': 0,
        'no_tag_in_segmentation': 0,
        'calculation_error': 0
    }
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Обработка"):
        filename = row['filename']
        weight = row['weight']
        
        if filename not in keypoints_dict:
            failed['no_keypoints'] += 1
            continue
        
        img_path = IMAGES_DIR / filename
        if not img_path.is_file():
            failed['no_file'] += 1
            continue
        
        # Получение масштаба через СЕГМЕНТАЦИЮ
        scale = get_scale_from_segmentation(img_path, seg_model, DEVICE, tag_class_id=2)
        if scale is None or scale <= 0:
            failed['no_tag_in_segmentation'] += 1
            continue
        
        kpts = keypoints_dict[filename]
        if len(kpts) < 5:
            failed['no_keypoints'] += 1
            continue
        
        try:
            p_pinbone = kpts[1]
            p_shoulder = kpts[2]
            length_px = np.linalg.norm(p_pinbone - p_shoulder)
            
            p_girth_bot = kpts[3]
            p_girth_top = kpts[4]
            depth_px = np.linalg.norm(p_girth_bot - p_girth_top)
            
            if length_px == 0 or depth_px == 0:
                failed['calculation_error'] += 1
                continue
            
            length_cm = length_px * scale
            depth_cm = depth_px * scale
            girth_cm = depth_cm * 2.5
            
            if length_cm < 50 or length_cm > 300 or girth_cm < 50 or girth_cm > 300:
                failed['calculation_error'] += 1
                continue
            
            volume_proxy = length_cm * (girth_cm ** 2)
            
            data_rows.append({
                'filename': filename,
                'volume_proxy': volume_proxy,
                'length_cm': length_cm,
                'girth_cm': girth_cm,
                'weight_kg': weight
            })
            
        except Exception as e:
            failed['calculation_error'] += 1
            continue
    
    print(f"\n✅ Успешно обработано: {len(data_rows)} изображений")
    print(f"\nПропущено:")
    for key, val in failed.items():
        print(f"  - {key}: {val}")
    
    if len(data_rows) < 20:
        print("\n❌ ОШИБКА: Недостаточно данных для обучения!")
        return
    
    # 4. Обучение регрессии
    print("\n[4/4] Обучение модели регрессии...")
    
    dataset = pd.DataFrame(data_rows)
    
    print("\nСтатистика датасета:")
    print(dataset[['length_cm', 'girth_cm', 'weight_kg']].describe())
    
    X = dataset[['volume_proxy', 'length_cm', 'girth_cm']].values
    y = dataset['weight_kg'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    reg_model = Ridge(alpha=1.0)
    reg_model.fit(X_train, y_train)
    
    y_pred_test = reg_model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    r2 = r2_score(y_test, y_pred_test)
    
    print("\n" + "="*70)
    print("РЕЗУЛЬТАТЫ")
    print("="*70)
    print(f"\nТестовая выборка:")
    print(f"  MAE:  {mae:.2f} kg")
    print(f"  RMSE: {rmse:.2f} kg")
    print(f"  R²:   {r2:.4f}")
    
    # Сохранение
    joblib.dump(reg_model, 'weight_regressor.pkl')
    print("\n✅ Модель сохранена: weight_regressor.pkl")
    
    dataset.to_csv('regression_dataset.csv', index=False)
    print("✅ Датасет сохранён: regression_dataset.csv")
    
    # График
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred_test, alpha=0.6, edgecolor='k')
    min_val = min(y_test.min(), y_pred_test.min())
    max_val = max(y_test.max(), y_pred_test.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    plt.xlabel('Actual Weight (kg)')
    plt.ylabel('Predicted Weight (kg)')
    plt.title(f'Regression (Segmentation): MAE={mae:.1f} kg, R²={r2:.3f}')
    plt.grid(True, alpha=0.3)
    plt.savefig('regression_results.png', dpi=150)
    print("✅ График сохранён: regression_results.png")
    plt.show()
    
    print("\n" + "="*70)
    print("ГОТОВО! Использовалась СЕГМЕНТАЦИЯ для поиска метки!")
    print("="*70)

if __name__ == "__main__":
    main()