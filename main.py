import sys
import os
import shutil
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS
import torch
from ultralytics import YOLO
import imagehash
from datetime import datetime
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QFileDialog,
                             QProgressBar, QListWidget, QListWidgetItem, QSplitter,
                             QScrollArea, QSlider, QGroupBox, QGridLayout, QCheckBox,
                             QMessageBox, QDialog, QTextEdit, QDialogButtonBox)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSize
from PyQt6.QtGui import QPixmap, QImage
import json
import pickle
from image_filters import ImageFilter

class ImageAnalyzer:
    def __init__(self, custom_weights=None):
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

        # Pesos dos critérios (podem ser customizados via treinamento)
        if custom_weights:
            self.weights = custom_weights
        else:
            self.weights = {
                'technical_quality': 0.25,
                'yolo_detection': 0.20,
                'composition': 0.20,
                'wide_angle': 0.15,
                'resolution': 0.12,
                'social_media': 0.08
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

            # Extrai data de criação da foto
            creation_date = self._get_image_creation_date(image_path)
            
            # Análises
            technical_score = self._analyze_technical_quality(img)
            yolo_score, detections = self._analyze_with_yolo(img)
            composition_score = self._analyze_composition(img, detections)
            wide_angle_score = self._analyze_wide_angle(img, detections, width, height)
            resolution_score = self._analyze_resolution(width, height)
            social_media_score = self._analyze_social_media_fit(width, height)

            # Calcula hash perceptual para detecção de duplicatas
            pil_img = Image.open(str(image_path))
            img_hash = str(imagehash.phash(pil_img))

            # Score final ponderado
            final_score = (
                technical_score * self.weights['technical_quality'] +
                yolo_score * self.weights['yolo_detection'] +
                composition_score * self.weights['composition'] +
                wide_angle_score * self.weights['wide_angle'] +
                resolution_score * self.weights['resolution'] +
                social_media_score * self.weights['social_media']
            )
            
            # Categoriza
            category = self._categorize_image(final_score, detections, width, height)
            
            # Verifica orientação (horizontal favorecida)
            is_horizontal = width > height
            orientation_bonus = 10 if is_horizontal else 0
            final_score = min(100, final_score + orientation_bonus)

            return {
                'path': str(image_path),
                'score': round(final_score, 2),
                'category': category,
                'technical_score': round(technical_score, 2),
                'yolo_score': round(yolo_score, 2),
                'composition_score': round(composition_score, 2),
                'wide_angle_score': round(wide_angle_score, 2),
                'resolution_score': round(resolution_score, 2),
                'social_media_score': round(social_media_score, 2),
                'detections': detections,
                'resolution': f"{width}x{height}",
                'aspect_ratio': round(width/height, 2),
                'hash': img_hash,
                'is_duplicate': False,
                'is_horizontal': is_horizontal,
                'creation_date': creation_date,
                'has_timestamp': self._detect_timestamp(img)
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

    def _analyze_wide_angle(self, img, detections, width, height):
        """Analisa se a imagem tem enquadramento aberto e visão ampla"""
        score = 50

        # 1. Diversidade de objetos detectados (não focado em uma coisa só)
        unique_classes = set(d['class'] for d in detections)
        if len(unique_classes) >= 3:
            score += 25  # Múltiplos elementos = visão ampla
        elif len(unique_classes) == 2:
            score += 15
        elif len(unique_classes) == 1 and len(detections) > 1:
            score += 5  # Vários do mesmo tipo pode ser ok
        else:
            score -= 20  # Muito focado ou vazio

        # 2. Tamanho relativo dos objetos detectados
        # Objetos menores em relação à imagem = enquadramento mais aberto
        if detections:
            from ultralytics import YOLO
            try:
                results = self.model(img, verbose=False)
                total_area = width * height
                avg_obj_size = 0

                for result in results:
                    boxes = result.boxes
                    if len(boxes) > 0:
                        obj_areas = []
                        for box in boxes:
                            xyxy = box.xyxy[0]
                            box_width = float(xyxy[2] - xyxy[0])
                            box_height = float(xyxy[3] - xyxy[1])
                            obj_area = box_width * box_height
                            obj_areas.append(obj_area / total_area)

                        if obj_areas:
                            avg_obj_size = sum(obj_areas) / len(obj_areas)

                # Objetos ocupando menos da imagem = mais contexto visível
                if avg_obj_size < 0.15:  # Menos de 15% da imagem
                    score += 20
                elif avg_obj_size < 0.30:  # Menos de 30%
                    score += 10
                elif avg_obj_size > 0.60:  # Mais de 60% = muito zoom
                    score -= 20

            except Exception as e:
                print(f"Erro ao calcular tamanho dos objetos: {e}")

        # 3. Análise de segmentação de regiões (céu, telhado, casa, terreno)
        # Imagens abertas geralmente têm múltiplas regiões distintas
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Divide a imagem em grid 3x3
        h, w = gray.shape
        grid_h, grid_w = h // 3, w // 3
        region_variances = []

        for i in range(3):
            for j in range(3):
                region = gray[i*grid_h:(i+1)*grid_h, j*grid_w:(j+1)*grid_w]
                region_variances.append(region.std())

        # Se as regiões têm variações diferentes, indica cena complexa e aberta
        variance_of_variances = np.std(region_variances)
        if variance_of_variances > 20:
            score += 15  # Muita variação entre regiões = cena ampla

        # 4. Aspect ratio - imagens mais largas (0.5x seria 2:1) tendem a ser mais abertas
        aspect_ratio = width / height
        if aspect_ratio >= 1.5:  # Panorâmica/landscape amplo
            score += 10

        return min(100, max(0, score))

    def _analyze_resolution(self, width, height):
        """Analisa a resolução da imagem - favorece fotos de alta qualidade"""
        score = 0
        total_pixels = width * height
        megapixels = total_pixels / 1_000_000

        # Score baseado em megapixels
        if megapixels >= 12:  # 12MP+ (4000x3000 ou similar) - excelente
            score = 100
        elif megapixels >= 8:  # 8MP+ (3264x2448) - muito bom
            score = 90
        elif megapixels >= 5:  # 5MP+ (2592x1944) - bom
            score = 75
        elif megapixels >= 3:  # 3MP+ (2048x1536) - aceitável
            score = 60
        elif megapixels >= 2:  # 2MP+ (1920x1080) - mínimo
            score = 40
        else:  # Abaixo de 2MP - baixa qualidade
            score = 20

        # Bonus para resoluções muito altas (fotografia profissional)
        if megapixels >= 20:  # 20MP+
            score = 100

        # Penaliza resoluções extremamente baixas
        if width < 1280 or height < 720:
            score = max(0, score - 30)

        return score

    def _get_image_creation_date(self, image_path):
        """Extrai data de criação da imagem de EXIF ou file timestamp"""
        try:
            pil_img = Image.open(str(image_path))
            exif = pil_img._getexif()
            if exif:
                for tag_id, value in exif.items():
                    tag = TAGS.get(tag_id, tag_id)
                    if tag == 'DateTimeOriginal' or tag == 'DateTime':
                        return datetime.strptime(value, '%Y:%m:%d %H:%M:%S')
        except:
            pass

        # Fallback para data de modificação do arquivo
        try:
            timestamp = os.path.getmtime(str(image_path))
            return datetime.fromtimestamp(timestamp)
        except:
            return datetime.min

    def _detect_timestamp(self, img):
        """Detecta se a imagem tem timestamp no topo"""
        height, width = img.shape[:2]

        # Analisa os primeiros 10% do topo da imagem
        top_region = img[0:int(height * 0.1), :]

        # Converte para escala de cinza
        gray = cv2.cvtColor(top_region, cv2.COLOR_BGR2GRAY)

        # Usa OCR básico - detecta se há texto no topo
        # Timestamps geralmente aparecem em amarelo/branco em fundo escuro ou vice-versa
        # Verifica contraste alto (indicativo de texto sobreposto)
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        white_pixels = np.sum(thresh == 255)
        total_pixels = thresh.size
        white_ratio = white_pixels / total_pixels

        # Se mais de 5% são pixels brancos (texto), provavelmente tem timestamp
        return white_ratio > 0.05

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

    def __init__(self, image_paths, custom_weights=None):
        super().__init__()
        self.image_paths = image_paths
        self.analyzer = ImageAnalyzer(custom_weights=custom_weights)
    
    def run(self):
        results = []
        total = len(self.image_paths)

        for i, path in enumerate(self.image_paths):
            result = self.analyzer.analyze_image(path)
            if result:  # Aceita todas as imagens (horizontais ganham +10 pontos no score)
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
        self.custom_weights = None
        self.analyzer = None  # Será criado quando necessário
        self.filter_stats = None  # Estatísticas de filtragem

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
        
        self.train_btn = QPushButton("🧠 Train AI")
        self.train_btn.clicked.connect(self.train_model)
        controls_layout.addWidget(self.train_btn)

        self.load_model_btn = QPushButton("📂 Load Model")
        self.load_model_btn.clicked.connect(self.load_trained_model)
        controls_layout.addWidget(self.load_model_btn)

        controls_layout.addWidget(QLabel("|"))  # Separador

        self.select_folder_btn = QPushButton("Select Image Folder")
        self.select_folder_btn.clicked.connect(self.select_folder)
        controls_layout.addWidget(self.select_folder_btn)

        self.analyze_btn = QPushButton("Analyze Photos")
        self.analyze_btn.clicked.connect(self.analyze_photos)
        self.analyze_btn.setEnabled(False)
        controls_layout.addWidget(self.analyze_btn)

        self.remove_timestamps_btn = QPushButton("Remove Timestamps")
        self.remove_timestamps_btn.clicked.connect(self.remove_timestamps_batch)
        self.remove_timestamps_btn.setEnabled(False)
        controls_layout.addWidget(self.remove_timestamps_btn)

        self.export_btn = QPushButton("Export Selected")
        self.export_btn.clicked.connect(self.export_selected)
        self.export_btn.setEnabled(False)
        controls_layout.addWidget(self.export_btn)

        self.view_exclusions_btn = QPushButton("📋 View Exclusions")
        self.view_exclusions_btn.clicked.connect(self.view_exclusions)
        self.view_exclusions_btn.setEnabled(False)
        controls_layout.addWidget(self.view_exclusions_btn)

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
        self.min_score_slider = QSlider(Qt.Orientation.Horizontal)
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
        
        # Checkboxes para orientação
        self.horizontal_only_check = QCheckBox("Horizontal Only")
        self.horizontal_only_check.setChecked(False)  # Desmarcado por padrão - mostra todas
        self.horizontal_only_check.checkStateChanged.connect(self.apply_filters)
        filter_layout.addWidget(self.horizontal_only_check)

        # Checkboxes para categorias
        self.category_checks = {}
        categories = ["Portfolio (High-End)", "Work in Progress", "Detail Shots", "Low Quality", "Duplicate"]
        for cat in categories:
            check = QCheckBox(cat)
            # Por padrão, não mostra duplicatas
            check.setChecked(cat != "Duplicate")
            check.checkStateChanged.connect(self.apply_filters)
            self.category_checks[cat] = check
            filter_layout.addWidget(check)
        
        filter_group.setLayout(filter_layout)
        main_layout.addWidget(filter_group)
        
        # Splitter principal
        splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Lista de imagens
        self.image_list = QListWidget()
        self.image_list.itemClicked.connect(self.show_image_preview)
        splitter.addWidget(self.image_list)
        
        # Preview
        preview_widget = QWidget()
        preview_layout = QVBoxLayout(preview_widget)
        
        self.preview_label = QLabel("Select an image to preview")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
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
    
    def train_model(self):
        """Treina o modelo baseado em pastas de imagens desejadas e indesejadas"""
        msg = QMessageBox()
        msg.setIcon(QMessageBox.Icon.Information)
        msg.setWindowTitle("Treinar IA - Instruções")
        msg.setText("Você precisa preparar 2 pastas com exemplos de imagens:\n\n"
                   "1️⃣ Pasta com imagens que você QUER (imagens boas)\n"
                   "2️⃣ Pasta com imagens que você NÃO QUER (imagens ruins)\n\n"
                   "Quanto mais exemplos, melhor o treinamento!\n"
                   "Recomendado: pelo menos 10 imagens em cada pasta.")
        msg.setStandardButtons(QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)

        if msg.exec() == QMessageBox.StandardButton.Cancel:
            return

        # Seleciona pasta de imagens desejadas
        wanted_folder = QFileDialog.getExistingDirectory(
            self, "Selecione a pasta com IMAGENS DESEJADAS (boas)"
        )
        if not wanted_folder:
            return

        # Seleciona pasta de imagens indesejadas
        not_wanted_folder = QFileDialog.getExistingDirectory(
            self, "Selecione a pasta com IMAGENS INDESEJADAS (ruins)"
        )
        if not wanted_folder:
            return

        # Importa o trainer
        try:
            from trainer import ImageSelectorTrainer
        except ImportError:
            QMessageBox.critical(
                self, "Erro",
                "Arquivo trainer.py não encontrado! Certifique-se de que está no mesmo diretório."
            )
            return

        # Mostra progresso
        self.statusBar().showMessage("Treinando modelo... Isso pode demorar alguns minutos.")
        self.train_btn.setEnabled(False)
        QApplication.processEvents()

        try:
            # Treina modelo
            trainer = ImageSelectorTrainer()
            weights, importance = trainer.train_from_folders(wanted_folder, not_wanted_folder)

            # Salva modelo
            model_path = trainer.save_model(weights, importance, 'trained_model.json')

            # Atualiza pesos no aplicativo
            self.custom_weights = weights
            self.analyzer = None  # Força recriação do analyzer com novos pesos

            # Mostra resultado
            result_text = "✅ TREINAMENTO CONCLUÍDO!\n\n"
            result_text += "📊 NOVOS PESOS OTIMIZADOS:\n"
            for key, value in weights.items():
                result_text += f"  • {key}: {value:.3f}\n"
            result_text += f"\n💾 Modelo salvo em: {model_path}\n\n"
            result_text += "Os novos pesos já estão aplicados e serão usados nas próximas análises!"

            # Dialog com resultado
            dialog = QDialog(self)
            dialog.setWindowTitle("Treinamento Concluído")
            dialog.setMinimumWidth(500)
            layout = QVBoxLayout()

            text_edit = QTextEdit()
            text_edit.setReadOnly(True)
            text_edit.setPlainText(result_text)
            layout.addWidget(text_edit)

            button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
            button_box.accepted.connect(dialog.accept)
            layout.addWidget(button_box)

            dialog.setLayout(layout)
            dialog.exec()

            self.statusBar().showMessage("Treinamento concluído! Modelo pronto para uso.")

        except Exception as e:
            QMessageBox.critical(
                self, "Erro no Treinamento",
                f"Erro ao treinar modelo:\n{str(e)}"
            )
            print(f"Erro detalhado: {e}")
            import traceback
            traceback.print_exc()

        finally:
            self.train_btn.setEnabled(True)

    def load_trained_model(self):
        """Carrega um modelo treinado anteriormente"""
        model_path, _ = QFileDialog.getOpenFileName(
            self, "Selecione o modelo treinado", "",
            "JSON Files (*.json);;All Files (*)"
        )

        if not model_path:
            return

        try:
            with open(model_path, 'r') as f:
                model_data = json.load(f)

            self.custom_weights = model_data['weights']
            self.analyzer = None  # Força recriação

            QMessageBox.information(
                self, "Modelo Carregado",
                f"✅ Modelo carregado com sucesso!\n\n"
                f"Os pesos personalizados agora estão ativos e serão usados nas análises."
            )

            self.statusBar().showMessage(f"Modelo carregado: {Path(model_path).name}")

        except Exception as e:
            QMessageBox.critical(
                self, "Erro",
                f"Erro ao carregar modelo:\n{str(e)}"
            )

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

        # Encontra todos os arquivos (incluindo não-imagens que serão filtrados)
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        all_files = []

        for ext in image_extensions:
            all_files.extend(Path(self.selected_folder).rglob(f'*{ext}'))
            all_files.extend(Path(self.selected_folder).rglob(f'*{ext.upper()}'))

        # Também pega arquivos não-imagem para reportar
        excluded_extensions = ['.pdf', '.doc', '.docx', '.xls', '.xlsx']
        for ext in excluded_extensions:
            all_files.extend(Path(self.selected_folder).rglob(f'*{ext}'))
            all_files.extend(Path(self.selected_folder).rglob(f'*{ext.upper()}'))

        if not all_files:
            self.statusBar().showMessage("No files found in folder")
            return

        # Aplica filtros de pré-processamento
        self.statusBar().showMessage(f"Found {len(all_files)} files. Applying filters...")
        QApplication.processEvents()

        image_filter = ImageFilter()

        # Filtra arquivos (inclui verificação de anotações vermelhas)
        valid_paths, excluded_paths = image_filter.filter_image_list(
            all_files,
            check_annotations=True,  # Verifica anotações (mais lento mas completo)
            verbose=False  # Não imprime no console
        )

        if not valid_paths:
            stats = image_filter.get_filter_stats(excluded_paths)
            msg = f"Nenhuma imagem válida encontrada!\n\n"
            msg += f"Total excluído: {stats['total_excluded']}\n"
            msg += f"  • Por extensão: {stats['by_extension']}\n"
            msg += f"  • Por palavra-chave: {stats['by_keyword']}\n"
            msg += f"  • Sem DJI/ano: {stats['by_no_dji_year']}\n"
            msg += f"  • Com anotações: {stats['by_annotations']}\n"

            QMessageBox.warning(self, "Nenhuma Imagem Válida", msg)
            self.statusBar().showMessage("No valid images after filtering")
            return

        # Mostra estatísticas de filtragem
        stats = image_filter.get_filter_stats(excluded_paths)
        filter_msg = f"✅ {len(valid_paths)} imagens válidas | "
        filter_msg += f"❌ {len(excluded_paths)} excluídas ("
        filter_msg += f"ext:{stats['by_extension']}, "
        filter_msg += f"nome:{stats['by_keyword']}, "
        filter_msg += f"sem DJI/ano:{stats['by_no_dji_year']}, "
        filter_msg += f"anotações:{stats['by_annotations']})"

        self.statusBar().showMessage(filter_msg)
        QApplication.processEvents()

        # Salva estatísticas para relatório
        self.filter_stats = {
            'total_files': len(all_files),
            'valid_images': len(valid_paths),
            'excluded_files': len(excluded_paths),
            'excluded_details': excluded_paths,
            'stats': stats
        }

        self.statusBar().showMessage(f"Analyzing {len(valid_paths)} valid images...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.image_list.clear()
        self.results = []

        # Inicia análise em thread (com pesos customizados se disponível)
        self.analysis_thread = AnalysisThread(valid_paths, custom_weights=self.custom_weights)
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
        self.remove_timestamps_btn.setEnabled(True)
        self.view_exclusions_btn.setEnabled(True)

        # Detecta duplicatas usando hash perceptual
        self.remove_duplicates()

        # Prioriza fotos recentes (últimas 10+ fotos)
        self.boost_recent_photos()

        # Ordena por score
        self.results.sort(key=lambda x: x['score'], reverse=True)

        self.apply_filters()

        duplicates_count = sum(1 for r in self.results if r['is_duplicate'])
        horizontal_count = sum(1 for r in self.results if r.get('is_horizontal', False))
        self.statusBar().showMessage(
            f"Analysis complete! {len(self.results)} images ({duplicates_count} duplicates, {horizontal_count} horizontal)"
        )

    def remove_duplicates(self):
        """Marca imagens duplicadas baseado em hash perceptual"""
        hash_dict = {}

        for result in self.results:
            img_hash = result['hash']

            if img_hash in hash_dict:
                # Encontrou duplicata - mantém a de maior score
                existing = hash_dict[img_hash]
                if result['score'] > existing['score']:
                    # Nova imagem tem score maior, marca a antiga como duplicata
                    existing['is_duplicate'] = True
                    existing['category'] = 'Duplicate'
                    hash_dict[img_hash] = result
                else:
                    # Imagem existente tem score maior, marca a nova como duplicata
                    result['is_duplicate'] = True
                    result['category'] = 'Duplicate'
            else:
                # Primeira vez vendo este hash
                hash_dict[img_hash] = result

    def boost_recent_photos(self):
        """Aumenta score das fotos mais recentes (trabalho finalizado)"""
        if not self.results:
            return

        # Ordena por data
        sorted_by_date = sorted(self.results, key=lambda x: x['creation_date'], reverse=True)

        # Pega as 10 fotos mais recentes (ou todas se tiver menos)
        recent_count = min(10, len(sorted_by_date))
        recent_photos = sorted_by_date[:recent_count]

        # Bonus decrescente: mais recente = mais bonus
        for i, photo in enumerate(recent_photos):
            bonus = 15 - (i * 1.5)  # 15 pontos para a mais recente, 13.5 para segunda, etc
            photo['score'] = min(100, photo['score'] + bonus)
            if not photo['is_duplicate']:
                photo['category'] = f"Recent Work ({photo['category']})"

    def apply_filters(self):
        min_score = self.min_score_slider.value()

        # Categorias selecionadas
        selected_categories = [
            cat for cat, check in self.category_checks.items()
            if check.isChecked()
        ]

        # Filtro de orientação
        horizontal_only = self.horizontal_only_check.isChecked()

        # Filtra resultados
        self.filtered_results = []
        for r in self.results:
            # Verifica categoria (aceita categorias compostas como "Recent Work (Portfolio)")
            category_match = any(cat in r['category'] for cat in selected_categories)

            # Aplica filtros
            if (r['score'] >= min_score and
                category_match and
                (not horizontal_only or r.get('is_horizontal', False))):
                self.filtered_results.append(r)
        
        # Atualiza lista
        self.image_list.clear()
        for result in self.filtered_results:
            filename = Path(result['path']).name
            item_text = f"{filename} - Score: {result['score']} - {result['category']}"
            item = QListWidgetItem(item_text)
            item.setData(Qt.ItemDataRole.UserRole, result)
            self.image_list.addItem(item)
        
        self.statusBar().showMessage(
            f"Showing {len(self.filtered_results)} of {len(self.results)} images"
        )
    
    def show_image_preview(self, item):
        result = item.data(Qt.ItemDataRole.UserRole)
        
        # Carrega e exibe imagem
        pixmap = QPixmap(result['path'])
        scaled_pixmap = pixmap.scaled(
            600, 400, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.preview_label.setPixmap(scaled_pixmap)
        
        # Atualiza info
        duplicate_info = " <b style='color: red;'>[DUPLICATE]</b>" if result.get('is_duplicate', False) else ""
        timestamp_info = " <b style='color: orange;'>[HAS TIMESTAMP]</b>" if result.get('has_timestamp', False) else ""
        orientation_info = "Horizontal" if result.get('is_horizontal', False) else "Vertical"
        date_str = result.get('creation_date', datetime.min).strftime('%Y-%m-%d %H:%M') if result.get('creation_date') else "Unknown"

        info_text = f"""
        <b>File:</b> {Path(result['path']).name}{duplicate_info}{timestamp_info}<br>
        <b>Overall Score:</b> {result['score']}/100<br>
        <b>Category:</b> {result['category']}<br>
        <b>Resolution:</b> {result['resolution']}<br>
        <b>Aspect Ratio:</b> {result['aspect_ratio']} ({orientation_info})<br>
        <b>Creation Date:</b> {date_str}<br>
        <br>
        <b>Detailed Scores:</b><br>
        - Technical Quality: {result['technical_score']}/100<br>
        - YOLO Detection: {result['yolo_score']}/100<br>
        - Composition: {result['composition_score']}/100<br>
        - Wide Angle View: {result['wide_angle_score']}/100<br>
        - Resolution Quality: {result['resolution_score']}/100<br>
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
            json.dump(self.filtered_results, f, indent=2, default=str)

        # Salva relatório de exclusões
        if self.filter_stats:
            exclusions_path = Path(output_folder) / "exclusions_report.json"
            with open(exclusions_path, 'w', encoding='utf-8') as f:
                json.dump(self.filter_stats, f, indent=2, default=str)

        self.statusBar().showMessage(
            f"Exported {copied} images to {output_folder}"
        )

    def remove_timestamps_batch(self):
        """Remove timestamps das imagens filtradas que têm timestamp"""
        if not self.filtered_results:
            self.statusBar().showMessage("No images to process")
            return

        # Conta quantas têm timestamp
        images_with_timestamp = [r for r in self.filtered_results if r.get('has_timestamp', False)]

        if not images_with_timestamp:
            self.statusBar().showMessage("No timestamps detected in filtered images")
            return

        output_folder = QFileDialog.getExistingDirectory(
            self, "Select Output Folder for Timestamp-Free Images"
        )

        if not output_folder:
            return

        output_path = Path(output_folder)
        output_path.mkdir(parents=True, exist_ok=True)

        processed = 0
        for result in images_with_timestamp:
            try:
                # Carrega imagem
                img = cv2.imread(result['path'])
                height, width = img.shape[:2]

                # Remove os primeiros 10% do topo (onde geralmente está o timestamp)
                crop_height = int(height * 0.10)
                img_cropped = img[crop_height:, :]

                # Salva com "_no_timestamp" no nome
                src_path = Path(result['path'])
                dst_path = output_path / f"{src_path.stem}_no_timestamp{src_path.suffix}"

                cv2.imwrite(str(dst_path), img_cropped, [cv2.IMWRITE_JPEG_QUALITY, 95])
                processed += 1

            except Exception as e:
                print(f"Error processing {result['path']}: {e}")

        self.statusBar().showMessage(
            f"Processed {processed} images with timestamp removal to {output_folder}"
        )

    def view_exclusions(self):
        """Mostra relatório detalhado de arquivos excluídos"""
        if not self.filter_stats:
            QMessageBox.information(
                self, "Nenhum Relatório",
                "Execute uma análise primeiro para ver o relatório de exclusões."
            )
            return

        stats = self.filter_stats['stats']
        excluded_details = self.filter_stats['excluded_details']

        # Cria texto do relatório
        report_text = "📊 RELATÓRIO DE FILTRAGEM\n"
        report_text += "=" * 60 + "\n\n"
        report_text += f"Total de arquivos encontrados: {self.filter_stats['total_files']}\n"
        report_text += f"✅ Imagens válidas: {self.filter_stats['valid_images']}\n"
        report_text += f"❌ Arquivos excluídos: {self.filter_stats['excluded_files']}\n\n"

        report_text += "RESUMO DE EXCLUSÕES:\n"
        report_text += f"  • Por extensão não suportada: {stats['by_extension']}\n"
        report_text += f"  • Por palavra-chave no nome: {stats['by_keyword']}\n"
        report_text += f"  • Sem 'DJI' ou ano no nome: {stats['by_no_dji_year']}\n"
        report_text += f"  • Com anotações vermelhas: {stats['by_annotations']}\n\n"

        report_text += "=" * 60 + "\n"
        report_text += "DETALHES DOS ARQUIVOS EXCLUÍDOS:\n"
        report_text += "=" * 60 + "\n\n"

        # Agrupa por motivo
        by_reason = {}
        for path, reason in excluded_details.items():
            if reason not in by_reason:
                by_reason[reason] = []
            by_reason[reason].append(Path(path).name)

        for reason, files in sorted(by_reason.items()):
            report_text += f"\n{reason} ({len(files)} arquivos):\n"
            for filename in sorted(files)[:20]:  # Mostra no máximo 20 por categoria
                report_text += f"  • {filename}\n"
            if len(files) > 20:
                report_text += f"  ... e mais {len(files) - 20} arquivos\n"

        # Mostra em dialog
        dialog = QDialog(self)
        dialog.setWindowTitle("Relatório de Exclusões")
        dialog.setMinimumSize(700, 600)
        layout = QVBoxLayout()

        text_edit = QTextEdit()
        text_edit.setReadOnly(True)
        text_edit.setPlainText(report_text)
        text_edit.setFont(QApplication.font())
        layout.addWidget(text_edit)

        # Botão para salvar relatório
        button_layout = QHBoxLayout()

        save_btn = QPushButton("💾 Salvar Relatório")
        save_btn.clicked.connect(lambda: self.save_exclusions_report(report_text))
        button_layout.addWidget(save_btn)

        close_btn = QPushButton("Fechar")
        close_btn.clicked.connect(dialog.close)
        button_layout.addWidget(close_btn)

        layout.addLayout(button_layout)
        dialog.setLayout(layout)
        dialog.exec()

    def save_exclusions_report(self, report_text):
        """Salva o relatório de exclusões em arquivo"""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Salvar Relatório de Exclusões",
            "exclusions_report.txt",
            "Text Files (*.txt);;All Files (*)"
        )

        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(report_text)

                QMessageBox.information(
                    self, "Relatório Salvo",
                    f"Relatório salvo com sucesso em:\n{file_path}"
                )
            except Exception as e:
                QMessageBox.critical(
                    self, "Erro",
                    f"Erro ao salvar relatório:\n{str(e)}"
                )


def main():
    app = QApplication(sys.argv)
    window = PhotoSelectorApp()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
