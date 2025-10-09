"""
Filtros de pré-processamento para eliminar imagens indesejadas
"""
import re
import cv2
import numpy as np
from pathlib import Path


class ImageFilter:
    def __init__(self):
        """Inicializa filtros de imagem"""
        # Extensões de arquivos não-imagem para excluir
        self.excluded_extensions = {
            '.pdf', '.doc', '.docx', '.xls', '.xlsx',
            '.ppt', '.pptx', '.txt', '.zip', '.rar'
        }

        # Palavras-chave no nome do arquivo para excluir
        self.excluded_keywords = ['screenshot', 'whatsapp', 'whats']

        # Padrões regex para DJI e ano
        self.dji_pattern = re.compile(r'dji', re.IGNORECASE)
        self.year_pattern = re.compile(r'20\d{2}')  # Anos 2000-2099

    def should_exclude_file(self, file_path):
        """
        Verifica se um arquivo deve ser excluído baseado em todos os critérios.
        Retorna (should_exclude: bool, reason: str)
        """
        path = Path(file_path)
        filename = path.name.lower()

        # 1. Eliminar PDFs, DOC, DOCX, XLS, XLSX
        if path.suffix.lower() in self.excluded_extensions:
            return True, f"Tipo de arquivo não suportado: {path.suffix}"

        # 2. Arquivos com nome incluindo 'screenshot', 'whatsapp'
        for keyword in self.excluded_keywords:
            if keyword in filename:
                return True, f"Nome contém palavra excluída: '{keyword}'"

        # 5. Imagens que não contém DJI ou ano no nome
        has_dji = bool(self.dji_pattern.search(path.name))
        has_year = bool(self.year_pattern.search(path.name))

        if not has_dji and not has_year:
            return True, "Nome não contém 'DJI' nem ano (20XX)"

        return False, ""

    def has_red_annotations(self, image_path, red_threshold=0.02):
        """
        Detecta se a imagem tem anotações ou quadrados vermelhos.

        Args:
            image_path: Caminho para a imagem
            red_threshold: Percentual mínimo de pixels vermelhos para considerar anotação (0.02 = 2%)

        Returns:
            (has_annotations: bool, red_percentage: float, details: str)
        """
        try:
            img = cv2.imread(str(image_path))
            if img is None:
                return False, 0.0, "Não foi possível ler a imagem"

            # Converte para HSV para detectar vermelho puro
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

            # Máscara para vermelho puro (#FF0000 ou próximo)
            # Vermelho em HSV tem dois ranges (wraparound no H)
            lower_red1 = np.array([0, 100, 100])
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([170, 100, 100])
            upper_red2 = np.array([180, 255, 255])

            mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
            mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
            red_mask = cv2.bitwise_or(mask1, mask2)

            # Calcula percentual de pixels vermelhos
            total_pixels = img.shape[0] * img.shape[1]
            red_pixels = np.count_nonzero(red_mask)
            red_percentage = (red_pixels / total_pixels) * 100

            # Detecta linhas/retângulos vermelhos (possíveis anotações)
            # Dilata a máscara para conectar pixels próximos
            kernel = np.ones((5, 5), np.uint8)
            dilated = cv2.dilate(red_mask, kernel, iterations=2)

            # Encontra contornos
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Verifica se há retângulos grandes (possíveis anotações)
            has_rectangles = False
            for contour in contours:
                area = cv2.contourArea(contour)
                # Se o contorno tem área significativa (mais de 0.1% da imagem)
                if area > total_pixels * 0.001:
                    x, y, w, h = cv2.boundingRect(contour)
                    # Verifica se é retangular
                    aspect_ratio = w / h if h > 0 else 0
                    if 0.2 < aspect_ratio < 5:  # Retângulo razoável
                        has_rectangles = True
                        break

            # Considera anotação se:
            # 1. Tem mais de X% de pixels vermelhos OU
            # 2. Tem retângulos vermelhos detectados
            has_annotations = (red_percentage > red_threshold) or has_rectangles

            details = f"{red_percentage:.2f}% pixels vermelhos"
            if has_rectangles:
                details += ", retângulos detectados"

            return has_annotations, red_percentage, details

        except Exception as e:
            return False, 0.0, f"Erro ao processar: {str(e)}"

    def is_duplicate_hash(self, hash1, hash2, threshold=5):
        """
        Compara dois hashes perceptuais para determinar se são duplicatas.

        Args:
            hash1, hash2: Strings de hash perceptual
            threshold: Distância Hamming máxima para considerar duplicata (padrão: 5)

        Returns:
            bool: True se são duplicatas
        """
        if not hash1 or not hash2:
            return False

        # Calcula distância Hamming
        distance = sum(c1 != c2 for c1, c2 in zip(hash1, hash2))
        return distance <= threshold

    def filter_image_list(self, image_paths, check_annotations=True, verbose=True):
        """
        Filtra uma lista de caminhos de imagem baseado em todos os critérios.

        Args:
            image_paths: Lista de caminhos de imagem
            check_annotations: Se True, verifica anotações vermelhas (mais lento)
            verbose: Se True, imprime informações sobre exclusões

        Returns:
            (valid_paths: list, excluded_paths: dict)
            excluded_paths é um dicionário {path: reason}
        """
        valid_paths = []
        excluded_paths = {}

        for path in image_paths:
            # Verifica critérios básicos (nome, extensão)
            should_exclude, reason = self.should_exclude_file(path)

            if should_exclude:
                excluded_paths[str(path)] = reason
                if verbose:
                    print(f"❌ Excluído: {Path(path).name} - {reason}")
                continue

            # Verifica anotações vermelhas (opcional, mais lento)
            if check_annotations:
                has_annotations, red_pct, details = self.has_red_annotations(path)
                if has_annotations:
                    reason = f"Contém anotações vermelhas ({details})"
                    excluded_paths[str(path)] = reason
                    if verbose:
                        print(f"❌ Excluído: {Path(path).name} - {reason}")
                    continue

            # Se passou por todos os filtros, adiciona à lista válida
            valid_paths.append(path)
            if verbose:
                print(f"✅ Aceito: {Path(path).name}")

        return valid_paths, excluded_paths

    def get_filter_stats(self, excluded_paths):
        """
        Gera estatísticas sobre os arquivos excluídos.

        Args:
            excluded_paths: Dicionário {path: reason} de arquivos excluídos

        Returns:
            dict com estatísticas
        """
        stats = {
            'total_excluded': len(excluded_paths),
            'by_extension': 0,
            'by_keyword': 0,
            'by_no_dji_year': 0,
            'by_annotations': 0
        }

        for reason in excluded_paths.values():
            if 'Tipo de arquivo' in reason:
                stats['by_extension'] += 1
            elif 'palavra excluída' in reason:
                stats['by_keyword'] += 1
            elif 'DJI' in reason or 'ano' in reason:
                stats['by_no_dji_year'] += 1
            elif 'anotações' in reason:
                stats['by_annotations'] += 1

        return stats


# Função auxiliar para testar
def test_filter():
    """Testa o filtro com alguns exemplos"""
    filter = ImageFilter()

    test_files = [
        "DJI_2023_image.jpg",           # ✅ OK - tem DJI e ano
        "roofing_2024.jpg",              # ✅ OK - tem ano
        "DJI_photo.png",                 # ✅ OK - tem DJI
        "random_photo.jpg",              # ❌ sem DJI nem ano
        "screenshot_20231201.jpg",       # ❌ screenshot
        "whatsapp_image.jpg",            # ❌ whatsapp
        "document.pdf",                  # ❌ PDF
        "spreadsheet.xlsx",              # ❌ Excel
    ]

    print("🧪 TESTANDO FILTROS:")
    print("=" * 60)

    for filename in test_files:
        should_exclude, reason = filter.should_exclude_file(filename)
        status = "❌ EXCLUIR" if should_exclude else "✅ ACEITAR"
        print(f"{status}: {filename}")
        if reason:
            print(f"   Motivo: {reason}")

    print("=" * 60)


if __name__ == '__main__':
    test_filter()
