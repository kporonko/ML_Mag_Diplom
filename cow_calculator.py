import cv2
import numpy as np
import joblib
import os

class CowWeightCalculator:
    def __init__(self, model_path='weight_regressor.pkl', real_tag_cm=5.0):
        self.real_tag_cm = real_tag_cm
        self.reg_model = None
        
        # Загрузка регрессии
        if os.path.exists(model_path):
            try:
                self.reg_model = joblib.load(model_path)
                print(f"[INFO] Регрессия загружена из {model_path}")
            except Exception as e:
                print(f"[ERROR] Ошибка загрузки: {e}")
        else:
            print(f"[WARN] Файл {model_path} не найден")

    def get_scale_from_segmentation(self, segmentation_mask, tag_class_id=2):
        """
        Извлекает масштаб из маски сегментации
        
        Parameters:
        -----------
        segmentation_mask : numpy array (H, W)
            Маска где каждый пиксель = номер класса (0, 1, 2)
        tag_class_id : int
            ID класса метки (по умолчанию 2)
        
        Returns:
        --------
        float or None : масштаб см/пиксель
        """
        if segmentation_mask is None:
            print("[ERROR] Маска сегментации None")
            return None
        
        # Создаём бинарную маску только для метки (класс 2)
        tag_mask = (segmentation_mask == tag_class_id).astype(np.uint8) * 255
        
        # Проверка: есть ли пиксели метки?
        tag_pixels = np.sum(tag_mask > 0)
        if tag_pixels == 0:
            print(f"[WARN] Метка (класс {tag_class_id}) не найдена в маске")
            return None
        
        print(f"[INFO] Найдено {tag_pixels} пикселей метки")
        
        # Поиск контуров метки
        contours, _ = cv2.findContours(tag_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            print("[WARN] Контуры метки не найдены")
            return None
        
        # Берём самый большой контур (на случай шума)
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        if area < 50:  # Минимальная площадь
            print(f"[WARN] Площадь метки слишком мала: {area} px²")
            return None
        
        # Вычисляем диаметр через минимальный охватывающий круг
        (center_x, center_y), radius = cv2.minEnclosingCircle(largest_contour)
        diameter_px = radius * 2
        
        if diameter_px <= 0:
            print("[ERROR] Некорректный диаметр метки")
            return None
        
        # Вычисляем масштаб
        scale = self.real_tag_cm / diameter_px
        
        print(f"[INFO] Метка найдена:")
        print(f"  Центр: ({center_x:.1f}, {center_y:.1f})")
        print(f"  Диаметр: {diameter_px:.1f} px")
        print(f"  Масштаб: {scale:.6f} см/px")
        
        return scale

    def calculate(self, keypoints, segmentation_mask=None):
        """
        Вычисляет вес по keypoints и маске сегментации
        
        Parameters:
        -----------
        keypoints : list of lists
            Список [[x,y], [x,y]...] - 9 точек
        segmentation_mask : numpy array (H, W)
            Маска сегментации с классами
        
        Returns:
        --------
        dict or None : {'weight_kg': float, 'length_cm': float, ...}
        str or None : сообщение об ошибке
        """
        if self.reg_model is None:
            return None, "Регрессия не загружена"

        # 1. Получаем масштаб из маски сегментации
        if segmentation_mask is None:
            return None, "Маска сегментации не передана"
        
        scale = self.get_scale_from_segmentation(segmentation_mask, tag_class_id=2)
        
        if scale is None or scale <= 0:
            return None, "Не удалось вычислить масштаб из маски"

        # 2. Вычисляем размеры из keypoints
        try:
            kpts = np.array(keypoints)
            
            if len(kpts) < 5:
                return None, f"Недостаточно keypoints: {len(kpts)}"
            
            # Индексы из COCO JSON:
            # 0: wither
            # 1: pinbone
            # 2: shoulderbone
            # 3: front_girth_bottom
            # 4: front_girth_top
            
            p_pinbone = kpts[1]      # index 1
            p_shoulder = kpts[2]     # index 2
            length_px = np.linalg.norm(p_pinbone - p_shoulder)

            p_girth_bot = kpts[3]    # index 3
            p_girth_top = kpts[4]    # index 4
            depth_px = np.linalg.norm(p_girth_bot - p_girth_top)
            
        except Exception as e:
            return None, f"Ошибка обработки keypoints: {e}"

        if length_px == 0 or depth_px == 0:
            return None, "Некорректные расстояния (= 0)"

        # 3. Перевод в сантиметры
        length_cm = length_px * scale
        depth_cm = depth_px * scale
        girth_cm = depth_cm * 2.5  # Эвристика для обхвата

        # Проверка на адекватность
        if length_cm < 50 or length_cm > 300:
            return None, f"Длина вне допустимого диапазона: {length_cm:.1f} см"
        
        if girth_cm < 50 or girth_cm > 300:
            return None, f"Обхват вне допустимого диапазона: {girth_cm:.1f} см"

        # 4. Подготовка признаков для регрессии
        volume_proxy = length_cm * (girth_cm ** 2)
        features = [[volume_proxy, length_cm, girth_cm]]
        
        # 5. Предсказание веса
        try:
            weight = self.reg_model.predict(features)[0]
        except Exception as e:
            return None, f"Ошибка предсказания регрессии: {e}"

        return {
            "weight_kg": round(float(weight), 2),
            "length_cm": round(float(length_cm), 1),
            "girth_cm": round(float(girth_cm), 1),
            "depth_cm": round(float(depth_cm), 1),
            "scale": float(scale)
        }, None