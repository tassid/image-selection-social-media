import json
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import pickle
from main import ImageAnalyzer

class ImageSelectorTrainer:
    def __init__(self):
        """Inicializa o treinador"""
        self.analyzer = ImageAnalyzer()
        self.model = LogisticRegression(max_iter=1000)
        self.scaler = StandardScaler()
        self.feature_names = [
            'technical_score',
            'yolo_score',
            'composition_score',
            'wide_angle_score',
            'resolution_score',
            'social_media_score',
            'aspect_ratio',
            'num_detections',
            'has_person',
            'has_ladder',
            'has_truck'
        ]

    def extract_features(self, image_result):
        """Extrai features de uma imagem analisada"""
        if image_result is None:
            return None

        # Features baseadas nos scores
        features = [
            image_result['technical_score'],
            image_result['yolo_score'],
            image_result['composition_score'],
            image_result['wide_angle_score'],
            image_result['resolution_score'],
            image_result['social_media_score'],
            image_result['aspect_ratio'],
            len(image_result['detections'])
        ]

        # Features binárias de detecção
        detections = image_result['detections']
        has_person = 1 if any(d['class'] == 'person' for d in detections) else 0
        has_ladder = 1 if any(d['class'] == 'ladder' for d in detections) else 0
        has_truck = 1 if any(d['class'] == 'truck' for d in detections) else 0

        features.extend([has_person, has_ladder, has_truck])

        return np.array(features)

    def train_from_folders(self, wanted_folder, not_wanted_folder):
        """
        Treina o modelo baseado em duas pastas:
        - wanted_folder: imagens que você QUER
        - not_wanted_folder: imagens que você NÃO QUER
        """
        print("🚀 Iniciando treinamento...")
        print(f"📁 Pasta de imagens desejadas: {wanted_folder}")
        print(f"📁 Pasta de imagens indesejadas: {not_wanted_folder}")

        # Coleta imagens
        wanted_paths = self._get_image_paths(wanted_folder)
        not_wanted_paths = self._get_image_paths(not_wanted_folder)

        print(f"✅ Encontradas {len(wanted_paths)} imagens desejadas")
        print(f"❌ Encontradas {len(not_wanted_paths)} imagens indesejadas")

        if len(wanted_paths) == 0 or len(not_wanted_paths) == 0:
            raise ValueError("Você precisa de pelo menos 1 imagem em cada pasta!")

        # Analisa imagens desejadas
        print("\n📊 Analisando imagens desejadas...")
        wanted_features = []
        wanted_labels = []
        for i, path in enumerate(wanted_paths):
            print(f"  [{i+1}/{len(wanted_paths)}] {path.name}")
            result = self.analyzer.analyze_image(path)
            if result:
                features = self.extract_features(result)
                if features is not None:
                    wanted_features.append(features)
                    wanted_labels.append(1)  # Label 1 = QUER

        # Analisa imagens indesejadas
        print("\n📊 Analisando imagens indesejadas...")
        not_wanted_features = []
        not_wanted_labels = []
        for i, path in enumerate(not_wanted_paths):
            print(f"  [{i+1}/{len(not_wanted_paths)}] {path.name}")
            result = self.analyzer.analyze_image(path)
            if result:
                features = self.extract_features(result)
                if features is not None:
                    not_wanted_features.append(features)
                    not_wanted_labels.append(0)  # Label 0 = NÃO QUER

        # Combina datasets
        X = np.array(wanted_features + not_wanted_features)
        y = np.array(wanted_labels + not_wanted_labels)

        print(f"\n🔢 Total de {len(X)} imagens processadas para treinamento")
        print(f"   - {sum(y == 1)} imagens desejadas")
        print(f"   - {sum(y == 0)} imagens indesejadas")

        # Normaliza features
        X_scaled = self.scaler.fit_transform(X)

        # Treina modelo
        print("\n🧠 Treinando modelo de machine learning...")
        self.model.fit(X_scaled, y)

        # Calcula importância das features
        feature_importance = self._calculate_feature_importance()

        # Gera novos pesos otimizados
        optimized_weights = self._generate_optimized_weights(feature_importance)

        print("\n✅ Treinamento concluído!")
        print("\n📊 IMPORTÂNCIA DAS CARACTERÍSTICAS:")
        for name, importance in sorted(feature_importance.items(),
                                       key=lambda x: abs(x[1]),
                                       reverse=True):
            symbol = "✅" if importance > 0 else "❌"
            print(f"   {symbol} {name}: {importance:+.3f}")

        print("\n⚖️ NOVOS PESOS OTIMIZADOS:")
        for key, value in optimized_weights.items():
            print(f"   • {key}: {value:.3f}")

        return optimized_weights, feature_importance

    def _get_image_paths(self, folder):
        """Encontra todas as imagens em uma pasta (incluindo subpastas recursivamente)"""
        folder_path = Path(folder)
        if not folder_path.exists():
            raise ValueError(f"Pasta não encontrada: {folder}")

        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        paths = []
        for ext in extensions:
            # Busca recursivamente com rglob (inclui subpastas)
            paths.extend(folder_path.rglob(f'*{ext}'))
            paths.extend(folder_path.rglob(f'*{ext.upper()}'))

        return paths

    def _calculate_feature_importance(self):
        """Calcula importância de cada feature baseado nos coeficientes do modelo"""
        coefficients = self.model.coef_[0]

        # Mapeia coeficientes para nomes de features
        importance = {}
        for i, name in enumerate(self.feature_names):
            importance[name] = coefficients[i]

        return importance

    def _generate_optimized_weights(self, feature_importance):
        """Gera novos pesos baseado na importância das features"""
        # Pega apenas os scores principais (ignora features auxiliares)
        main_scores = {
            'technical_quality': feature_importance['technical_score'],
            'yolo_detection': feature_importance['yolo_score'],
            'composition': feature_importance['composition_score'],
            'wide_angle': feature_importance['wide_angle_score'],
            'resolution': feature_importance['resolution_score'],
            'social_media': feature_importance['social_media_score']
        }

        # Normaliza para somarem 1.0 (mantendo sinal)
        total = sum(abs(v) for v in main_scores.values())
        if total == 0:
            total = 1

        optimized = {}
        for key, value in main_scores.items():
            # Mantém valores positivos (features importantes) e penaliza negativos
            normalized = abs(value) / total
            optimized[key] = max(0.01, normalized)  # Mínimo de 0.01

        # Re-normaliza para garantir que soma = 1.0
        total_weight = sum(optimized.values())
        for key in optimized:
            optimized[key] = optimized[key] / total_weight

        return optimized

    def save_model(self, weights, feature_importance, filepath='trained_model.json'):
        """Salva o modelo treinado"""
        model_data = {
            'weights': weights,
            'feature_importance': feature_importance,
            'feature_names': self.feature_names
        }

        # Salva pesos otimizados
        with open(filepath, 'w') as f:
            json.dump(model_data, f, indent=2)

        # Salva modelo sklearn
        with open(filepath.replace('.json', '.pkl'), 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler
            }, f)

        print(f"\n💾 Modelo salvo em: {filepath}")
        return filepath

    def predict(self, image_path):
        """Prediz se uma imagem é desejada ou não"""
        result = self.analyzer.analyze_image(image_path)
        if result is None:
            return None

        features = self.extract_features(result)
        if features is None:
            return None

        features_scaled = self.scaler.transform([features])
        prediction = self.model.predict(features_scaled)[0]
        probability = self.model.predict_proba(features_scaled)[0]

        return {
            'prediction': 'WANTED' if prediction == 1 else 'NOT_WANTED',
            'confidence': max(probability),
            'probability_wanted': probability[1],
            'probability_not_wanted': probability[0]
        }


def main():
    """Função principal para treinamento via linha de comando"""
    import sys

    if len(sys.argv) < 3:
        print("❌ Uso: python trainer.py <pasta_imagens_desejadas> <pasta_imagens_indesejadas>")
        print("\nExemplo:")
        print("  python trainer.py ./images_wanted ./images_not_wanted")
        sys.exit(1)

    wanted_folder = sys.argv[1]
    not_wanted_folder = sys.argv[2]

    trainer = ImageSelectorTrainer()

    try:
        weights, importance = trainer.train_from_folders(wanted_folder, not_wanted_folder)
        trainer.save_model(weights, importance)

        print("\n" + "="*60)
        print("🎉 TREINAMENTO CONCLUÍDO COM SUCESSO!")
        print("="*60)
        print("\n📝 PRÓXIMOS PASSOS:")
        print("1. Os novos pesos foram salvos em 'trained_model.json'")
        print("2. Copie os pesos e cole em main.py (linha 42)")
        print("3. Execute o aplicativo normalmente")
        print("\nOu use o aplicativo com interface gráfica para carregar o modelo!")

    except Exception as e:
        print(f"\n❌ Erro durante treinamento: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
