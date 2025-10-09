# 🔍 Sistema de Filtros Automáticos

O sistema agora possui filtros automáticos que excluem imagens indesejadas **antes** da análise com IA, economizando tempo e recursos.

## 📋 Critérios de Filtragem

### 1️⃣ Extensões de Arquivo Não Suportadas

❌ **Automaticamente excluídos:**
- `.pdf` - Documentos PDF
- `.doc`, `.docx` - Documentos Word
- `.xls`, `.xlsx` - Planilhas Excel
- `.ppt`, `.pptx` - Apresentações PowerPoint
- `.txt` - Arquivos de texto
- `.zip`, `.rar` - Arquivos comprimidos

### 2️⃣ Palavras-chave no Nome do Arquivo

❌ **Excluídos se o nome contiver:**
- `screenshot` - Capturas de tela
- `whatsapp` / `whats` - Imagens do WhatsApp
- (Geralmente são imagens de baixa qualidade ou não relacionadas ao trabalho)

**Exemplos:**
- ❌ `screenshot_20231201.jpg`
- ❌ `WhatsApp Image 2023-12-01.jpg`
- ❌ `whats_123.png`

### 3️⃣ Nome sem 'DJI' ou Ano

❌ **Excluídos se o nome NÃO contiver:**
- `DJI` (case-insensitive) - Imagens de drone
- OU anos no formato `20XX` (2000-2099)

**Exemplos:**
- ✅ `DJI_0123.jpg` - TEM DJI
- ✅ `roofing_2024_project.jpg` - TEM ano
- ✅ `DJI_photo_2023.jpg` - TEM ambos
- ❌ `random_photo.jpg` - NÃO TEM nenhum

> **Nota:** Este filtro assume que suas fotos profissionais sempre têm DJI (drone) ou ano no nome. Se você tem fotos válidas sem esses critérios, você pode desabilitar este filtro editando `image_filters.py`.

### 4️⃣ Imagens com Anotações Vermelhas

❌ **Excluídos se detectar:**
- Quadrados ou retângulos vermelhos (#FF0000 ou similar)
- Mais de 2% de pixels vermelhos puros na imagem
- Linhas ou marcações vermelhas (geralmente anotações)

**Como funciona:**
- Converte a imagem para HSV
- Detecta pixels vermelhos puros (saturação e valor altos)
- Identifica retângulos/contornos vermelhos
- Se encontrar marcações significativas, exclui a imagem

**Exemplos de detecção:**
- ❌ Imagens com setas vermelhas desenhadas
- ❌ Fotos com círculos vermelhos destacando defeitos
- ❌ Imagens com texto vermelho sobreposto
- ✅ Imagens com telhados vermelhos naturais (geralmente não são detectados como anotações)

### 5️⃣ Imagens Duplicadas

✅ **Detecção automática usando hash perceptual:**
- Calcula um "fingerprint" de cada imagem
- Compara imagens visualmente similares
- Mantém apenas a imagem com maior score
- Marca as outras como "Duplicate"

**Nota:** Duplicatas são detectadas APÓS a filtragem inicial, durante a análise.

---

## 🚀 Como Usar

### Interface Gráfica

1. Execute o aplicativo:
   ```bash
   python main.py
   ```

2. Selecione a pasta com imagens

3. Clique em **"Analyze Photos"**

4. O sistema automaticamente:
   - ✅ Aplica todos os filtros
   - 📊 Mostra estatísticas de exclusão
   - 🔍 Analisa apenas as imagens válidas

5. Clique em **"📋 View Exclusions"** para ver o relatório detalhado

### Relatório de Exclusões

O botão **"📋 View Exclusions"** mostra:
- Total de arquivos encontrados
- Quantidade de imagens válidas
- Quantidade e motivos das exclusões
- Lista detalhada de arquivos excluídos agrupados por motivo

**Você pode:**
- 💾 Salvar o relatório em `.txt`
- 📄 Ver detalhes de cada exclusão
- 📊 Verificar se alguma imagem foi excluída incorretamente

---

## 📊 Exemplo de Saída

Durante a análise, você verá:

```
✅ 45 imagens válidas | ❌ 23 excluídas (ext:5, nome:8, sem DJI/ano:7, anotações:3)
```

Onde:
- **ext:5** - 5 arquivos PDF/DOC/XLS excluídos
- **nome:8** - 8 screenshots/whatsapp excluídos
- **sem DJI/ano:7** - 7 imagens sem DJI ou ano no nome
- **anotações:3** - 3 imagens com marcações vermelhas

---

## ⚙️ Personalizando os Filtros

Se você quiser modificar os critérios, edite o arquivo `image_filters.py`:

### Adicionar mais palavras-chave para excluir:

```python
self.excluded_keywords = ['screenshot', 'whatsapp', 'whats', 'test', 'backup']
```

### Adicionar mais extensões para excluir:

```python
self.excluded_extensions = {
    '.pdf', '.doc', '.docx', '.xls', '.xlsx',
    '.gif', '.webp'  # Adicionar mais aqui
}
```

### Desabilitar o filtro de DJI/ano:

Em `image_filters.py`, comente estas linhas (adicione `#` no início):

```python
# 5. Imagens que não contém DJI ou ano no nome
# has_dji = bool(self.dji_pattern.search(path.name))
# has_year = bool(self.year_pattern.search(path.name))
#
# if not has_dji and not has_year:
#     return True, "Nome não contém 'DJI' nem ano (20XX)"
```

### Ajustar sensibilidade de detecção de anotações:

Modifique o `red_threshold` (padrão: 0.02 = 2%):

```python
has_annotations, red_pct, details = self.has_red_annotations(
    path,
    red_threshold=0.05  # 5% = menos sensível
)
```

---

## 🧪 Testar os Filtros

Você pode testar os filtros sem a interface:

```bash
python image_filters.py
```

Isso executará testes com nomes de arquivo de exemplo e mostrará quais seriam aceitos/excluídos.

---

## 📁 Arquivos Gerados

### Durante a Exportação

Quando você exporta as imagens selecionadas, o sistema salva:

1. **`analysis_report.json`** - Relatório completo da análise das imagens válidas
2. **`exclusions_report.json`** - Relatório de todos os arquivos excluídos e motivos

Ambos são salvos automaticamente na pasta de exportação.

---

## ❓ FAQ

### Por que minha imagem válida foi excluída?

1. Verifique o nome do arquivo - ele tem "DJI" ou "20XX"?
2. Abra **"📋 View Exclusions"** para ver o motivo específico
3. Se foi por anotações vermelhas, verifique se há marcações na imagem

### Posso desabilitar algum filtro?

Sim! Edite `image_filters.py` e comente as linhas do filtro que não quer usar.

### Os filtros são muito rigorosos/frouxos

Você pode ajustar os parâmetros em `image_filters.py`:
- Palavras-chave
- Extensões
- Threshold de detecção de vermelho
- Padrões regex para DJI/ano

### Como reverter uma exclusão incorreta?

1. Veja o relatório de exclusões
2. Identifique o motivo
3. Modifique o filtro correspondente
4. Execute a análise novamente

---

## 🎯 Dicas

1. **Sempre verifique o relatório de exclusões** após a primeira análise de uma pasta nova
2. **Ajuste os filtros** baseado nas suas necessidades específicas
3. **Mantenha uma convenção de nomes** consistente (ex: sempre incluir ano)
4. **Use o filtro de anotações** para limpar imagens marcadas/editadas automaticamente

---

## 🔧 Suporte

Se um filtro está excluindo imagens incorretamente:

1. Abra `image_filters.py`
2. Encontre a função `should_exclude_file()` ou `has_red_annotations()`
3. Ajuste os parâmetros conforme necessário
4. Teste novamente

Para ajuda adicional, verifique os comentários no código de `image_filters.py`.
