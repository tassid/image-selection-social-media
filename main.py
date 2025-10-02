import sys
import os
import shutil
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QFileDialog, 
                             QProgressBar, QListWidget, QListWidgetItem, QSplitter,
                             QScrollArea, QSlider, QGroupBox, QGridLayout, QCheckBox)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize
from PyQt5.QtGui import QPixmap, QImage
import json

class ImageAnalyzer:
    def __init__(self):
        """Inicializa o analisador com YOLO e configurações"""
        try:
            self.model = YOLO('yolov8n.pt')  # Usa modelo nano para velocidade
        except:
            print("Baixando modelo YOLO...")
            self.model = YOLO('yolov8n.pt')
        
        # Classes relevantes do COCO dataset
        self.relevant_classes = {
            0: 'person',      # Crew trabalhando
            2: 'car',         # Evitar muito foco em carros
            7: 'truck',       # Truck da empresa é bom
            16: 'dog',        # Pets podem distrair
            24: 'backpack',   # Equipamentos
            73: 'book',       # Blueprints/plans
            84: 'ladder'      # Essencial para roofing
        }
        
        # Pesos dos critérios
        self.weights = {
            'technical_quality': 0.35,
            'yolo_detection': 0.30,
            'composition': 0.20,
            'social_media': 0.15
        }
    
    def analyze_image(self, image_path):
        """Analisa uma imagem e retorna score + metadados"""
        try:
            # Carrega imagem
            img = cv2.imread(str(image_path))
            if img is None:
                return None
            
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            height, width = img.shape[:2]
            
            # Análises
            technical_score = self._analyze_technical_quality(img)
            yolo_score, detections = self._analyze_with_yolo(img)
            composition_score = self._analyze_composition(img, detections)
            social_media_score = self._analyze_social_media_fit(width, height)
            
            # Score final ponderado
            final_score = (
                technical_score * self.weights['technical_quality'] +
                yolo_score * self.weights['yolo_detection'] +
                composition_score * self.weights['composition'] +
                social_media_score * self.weights['social_media']
            )
            
            # Categoriza
            category = self._categorize_image(final_score, detections, width, height)
            
            return {
                'path': str(image_path),
                'score': round(final_score, 2),
                'category': category,
                'technical_score': round(technical_score, 2),
                'yolo_score': round(yolo_score, 2),
                'composition_score': round(composition_score, 2),
                'social_media_score': round(social_media_score, 2),
                'detections': detections,
                'resolution': f"{width}x{height}",
                'aspect_ratio': round(width/height, 2)
            }
        except Exception as e:
            print(f"Erro ao analisar {image_path}: {e}")
            return None
    
    def _analyze_technical_quality(self, img):
        """Analisa qualidade técnica: nitidez, iluminação, contraste"""
        score = 0
        
        # Nitidez usando Laplacian variance
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        sharpness_score = min(100, laplacian_var / 10)  # Normaliza
        score += sharpness_score * 0.4
        
        # Iluminação (evita muito escuro ou muito claro)
        brightness = np.mean(gray)
        if 50 <= brightness <= 200:
            brightness_score = 100
        else:
            brightness_score = max(0, 100 - abs(brightness - 125) / 2)
        score += brightness_score * 0.3
        
        # Contraste
        contrast = gray.std()
        contrast_score = min(100, contrast * 2)
        score += contrast_score * 0.2
        
        # Saturação de cores (importante para roofing)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        saturation = np.mean(hsv[:,:,1])
        saturation_score = min(100, saturation / 1.5)
        score += saturation_score * 0.1
        
        return score
    
    def _analyze_with_yolo(self, img):
        """Detecta objetos relevantes com YOLO"""
        score = 50  # Base score
        detections = []
        
        try:
            results = self.model(img, verbose=False)
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    
                    if cls in self.relevant_classes and conf > 0.5:
                        obj_name = self.relevant_classes[cls]
                        detections.append({
                            'class': obj_name,
                            'confidence': round(conf, 2)
                        })
                        
                        # Ajusta score baseado no objeto
                        if obj_name == 'person':
                            # Crew trabalhando é positivo
                            score += 15
                        elif obj_name == 'ladder':
                            # Ladder indica trabalho profissional
                            score += 20
                        elif obj_name == 'truck':
                            # Truck da empresa é bom
                            score += 10
                        elif obj_name == 'car':
                            # Carros demais distraem
                            if len([d for d in detections if d['class'] == 'car']) > 2:
                                score -= 10
            
            # Bonifica se não tem muitos objetos irrelevantes
            if len(detections) <= 5:
                score += 10
                
        except Exception as e:
            print(f"Erro no YOLO: {e}")
        
        return min(100, score), detections
    
    def _analyze_composition(self, img, detections):
        """Analisa composição arquitetônica"""
        score = 50
        height, width = img.shape[:2]
        
        # Detecta linhas (importante para telhados e siding)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, 
                                minLineLength=100, maxLineGap=10)
        
        if lines is not None:
            # Muitas linhas retas = boa composição para roofing
            num_lines = len(lines)
            line_score = min(30, num_lines / 2)
            score += line_score
            
            # Verifica linhas horizontais (ridge lines)
            horizontal_lines = 0
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
                if angle < 15 or angle > 165:  # Aproximadamente horizontal
                    horizontal_lines += 1
            
            if horizontal_lines > 3:
                score += 20  # Ridge lines visíveis
        
        # Regra dos terços (objetos importantes nos terços)
        if len(detections) > 0:
            score += 10
        
        return min(100, score)
    
    def _analyze_social_media_fit(self, width, height):
        """Analisa adequação para redes sociais"""
        score = 50
        aspect_ratio = width / height
        
        # Resolução mínima
        if width >= 1080 and height >= 1080:
            score += 30
        elif width >= 720 and height >= 720:
            score += 15
        
        # Aspect ratios ideais para social media
        # 1:1 (Instagram), 4:5 (Instagram portrait), 16:9 (landscape)
        if 0.95 <= aspect_ratio <= 1.05:  # Quadrado
            score += 20
        elif 0.75 <= aspect_ratio <= 0.85:  # 4:5
            score += 20
        elif 1.7 <= aspect_ratio <= 1.9:  # 16:9
            score += 15
        
        return min(100, score)
    
    def _categorize_image(self, score, detections, width, height):
        """Categoriza a imagem baseado no score e características"""
        if score >= 80:
            return "Portfolio (High-End)"
        elif score >= 65:
            if any(d['class'] == 'person' for d in detections):
                return "Work in Progress"
            else:
                return "Portfolio (High-End)"
        elif score >= 50:
            if width < 1080 or height < 1080:
                return "Detail Shots"
            else:
                return "Work in Progress"
        else:
            return "Low Quality"


class AnalysisThread(QThread):
    """Thread para análise assíncrona"""
    progress = pyqtSignal(int)
    result = pyqtSignal(dict)
    finished = pyqtSignal(list)
    
    def __init__(self, image_paths):
        super().__init__()
        self.image_paths = image_paths
        self.analyzer = ImageAnalyzer()
    
    def run(self):
        results = []
        total = len(self.image_paths)
        
        for i, path in enumerate(self.image_paths):
            result = self.analyzer.analyze_image(path)
            if result:
                results.append(result)
                self.result.emit(result)
            
            progress_percent = int((i + 1) / total * 100)
            self.progress.emit(progress_percent)
        
        self.finished.emit(results)


class PhotoSelectorApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.results = []
        self.filtered_results = []
        self.selected_folder = None
        self.output_folder = None
        
        self.init_ui()
    
    def init_ui(self):
        self.setWindowTitle("Roofing Photo Selector - AI Analysis")
        self.setGeometry(100, 100, 1400, 900)
        
        # Widget central
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        # Controles superiores
        controls_layout = QHBoxLayout()
        
        self.select_folder_btn = QPushButton("Select Image Folder")
        self.select_folder_btn.clicked.connect(self.select_folder)
        controls_layout.addWidget(self.select_folder_btn)
        
        self.analyze_btn = QPushButton("Analyze Photos")
        self.analyze_btn.clicked.connect(self.analyze_photos)
        self.analyze_btn.setEnabled(False)
        controls_layout.addWidget(self.analyze_btn)
        
        self.export_btn = QPushButton("Export Selected")
        self.export_btn.clicked.connect(self.export_selected)
        self.export_btn.setEnabled(False)
        controls_layout.addWidget(self.export_btn)
        
        controls_layout.addStretch()
        
        self.folder_label = QLabel("No folder selected")
        controls_layout.addWidget(self.folder_label)
        
        main_layout.addLayout(controls_layout)
        
        # Barra de progresso
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)
        
        # Filtros
        filter_group = QGroupBox("Filters")
        filter_layout = QHBoxLayout()
        
        filter_layout.addWidget(QLabel("Min Score:"))
        self.min_score_slider = QSlider(Qt.Horizontal)
        self.min_score_slider.setMinimum(0)
        self.min_score_slider.setMaximum(100)
        self.min_score_slider.setValue(50)
        self.min_score_slider.valueChanged.connect(self.apply_filters)
        filter_layout.addWidget(self.min_score_slider)
        
        self.min_score_label = QLabel("50")
        self.min_score_slider.valueChanged.connect(
            lambda v: self.min_score_label.setText(str(v))
        )
        filter_layout.addWidget(self.min_score_label)
        
        # Checkboxes para categorias
        self.category_checks = {}
        categories = ["Portfolio (High-End)", "Work in Progress", "Detail Shots", "Low Quality"]
        for cat in categories:
            check = QCheckBox(cat)
            check.setChecked(True)
            check.stateChanged.connect(self.apply_filters)
            self.category_checks[cat] = check
            filter_layout.addWidget(check)
        
        filter_group.setLayout(filter_layout)
        main_layout.addWidget(filter_group)
        
        # Splitter principal
        splitter = QSplitter(Qt.Horizontal)
        
        # Lista de imagens
        self.image_list = QListWidget()
        self.image_list.itemClicked.connect(self.show_image_preview)
        splitter.addWidget(self.image_list)
        
        # Preview
        preview_widget = QWidget()
        preview_layout = QVBoxLayout(preview_widget)
        
        self.preview_label = QLabel("Select an image to preview")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(600, 400)
        self.preview_label.setStyleSheet("border: 1px solid #ccc;")
        preview_layout.addWidget(self.preview_label)
        
        # Info da imagem
        self.info_label = QLabel("")
        self.info_label.setWordWrap(True)
        preview_layout.addWidget(self.info_label)
        
        splitter.addWidget(preview_widget)
        splitter.setSizes([400, 800])
        
        main_layout.addWidget(splitter)
        
        # Status bar
        self.statusBar().showMessage("Ready")
    
    def select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Image Folder")
        if folder:
            self.selected_folder = folder
            self.folder_label.setText(f"Folder: {folder}")
            self.analyze_btn.setEnabled(True)
            self.statusBar().showMessage(f"Selected: {folder}")
    
    def analyze_photos(self):
        if not self.selected_folder:
            return
        
        # Encontra todas as imagens
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_paths = []
        
        for ext in image_extensions:
            image_paths.extend(Path(self.selected_folder).rglob(f'*{ext}'))
            image_paths.extend(Path(self.selected_folder).rglob(f'*{ext.upper()}'))
        
        if not image_paths:
            self.statusBar().showMessage("No images found in folder")
            return
        
        self.statusBar().showMessage(f"Found {len(image_paths)} images. Analyzing...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.image_list.clear()
        self.results = []
        
        # Inicia análise em thread
        self.analysis_thread = AnalysisThread(image_paths)
        self.analysis_thread.progress.connect(self.update_progress)
        self.analysis_thread.result.connect(self.add_result)
        self.analysis_thread.finished.connect(self.analysis_finished)
        self.analysis_thread.start()
        
        self.analyze_btn.setEnabled(False)
    
    def update_progress(self, value):
        self.progress_bar.setValue(value)
    
    def add_result(self, result):
        self.results.append(result)
    
    def analysis_finished(self, results):
        self.progress_bar.setVisible(False)
        self.analyze_btn.setEnabled(True)
        self.export_btn.setEnabled(True)
        
        # Ordena por score
        self.results.sort(key=lambda x: x['score'], reverse=True)
        
        self.apply_filters()
        
        self.statusBar().showMessage(
            f"Analysis complete! {len(self.results)} images analyzed"
        )
    
    def apply_filters(self):
        min_score = self.min_score_slider.value()
        
        # Categorias selecionadas
        selected_categories = [
            cat for cat, check in self.category_checks.items() 
            if check.isChecked()
        ]
        
        # Filtra resultados
        self.filtered_results = [
            r for r in self.results 
            if r['score'] >= min_score and r['category'] in selected_categories
        ]
        
        # Atualiza lista
        self.image_list.clear()
        for result in self.filtered_results:
            filename = Path(result['path']).name
            item_text = f"{filename} - Score: {result['score']} - {result['category']}"
            item = QListWidgetItem(item_text)
            item.setData(Qt.UserRole, result)
            self.image_list.addItem(item)
        
        self.statusBar().showMessage(
            f"Showing {len(self.filtered_results)} of {len(self.results)} images"
        )
    
    def show_image_preview(self, item):
        result = item.data(Qt.UserRole)
        
        # Carrega e exibe imagem
        pixmap = QPixmap(result['path'])
        scaled_pixmap = pixmap.scaled(
            600, 400, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.preview_label.setPixmap(scaled_pixmap)
        
        # Atualiza info
        info_text = f"""
        <b>File:</b> {Path(result['path']).name}<br>
        <b>Overall Score:</b> {result['score']}/100<br>
        <b>Category:</b> {result['category']}<br>
        <b>Resolution:</b> {result['resolution']}<br>
        <b>Aspect Ratio:</b> {result['aspect_ratio']}<br>
        <br>
        <b>Detailed Scores:</b><br>
        - Technical Quality: {result['technical_score']}/100<br>
        - YOLO Detection: {result['yolo_score']}/100<br>
        - Composition: {result['composition_score']}/100<br>
        - Social Media Fit: {result['social_media_score']}/100<br>
        <br>
        <b>Detections:</b> {len(result['detections'])} objects<br>
        """
        
        if result['detections']:
            info_text += "<br>".join([
                f"- {d['class']} ({d['confidence']})" 
                for d in result['detections'][:5]
            ])
        
        self.info_label.setText(info_text)
    
    def export_selected(self):
        if not self.filtered_results:
            self.statusBar().showMessage("No images to export")
            return
        
        output_folder = QFileDialog.getExistingDirectory(
            self, "Select Output Folder"
        )
        
        if not output_folder:
            return
        
        # Cria subpastas por categoria
        categories = set(r['category'] for r in self.filtered_results)
        for cat in categories:
            cat_folder = Path(output_folder) / cat.replace(" ", "_")
            cat_folder.mkdir(parents=True, exist_ok=True)
        
        # Copia arquivos
        copied = 0
        for result in self.filtered_results:
            src = Path(result['path'])
            cat_folder = Path(output_folder) / result['category'].replace(" ", "_")
            dst = cat_folder / src.name
            
            try:
                shutil.copy2(src, dst)
                copied += 1
            except Exception as e:
                print(f"Error copying {src}: {e}")
        
        # Salva relatório JSON
        report_path = Path(output_folder) / "analysis_report.json"
        with open(report_path, 'w') as f:
            json.dump(self.filtered_results, f, indent=2)
        
        self.statusBar().showMessage(
            f"Exported {copied} images to {output_folder}"
        )


def main():
    app = QApplication(sys.argv)
    window = PhotoSelectorApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
