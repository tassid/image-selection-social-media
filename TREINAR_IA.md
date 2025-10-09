# 🧠 Como Treinar a IA para Selecionar Suas Imagens

Este guia explica como treinar a IA para aprender suas preferências de seleção de imagens.

## 📋 Pré-requisitos

Antes de começar, instale as dependências atualizadas:

```bash
pip install -r requirements.txt
```

## 🎯 Método 1: Interface Gráfica (Recomendado)

### Passo 1: Prepare suas pastas de exemplos

Crie duas pastas com exemplos de imagens:

```
📁 images_wanted/          ← Imagens que você QUER (boas)
   📷 foto1.jpg
   📷 foto2.jpg
   📷 ...

📁 images_not_wanted/      ← Imagens que você NÃO QUER (ruins)
   📷 foto_ruim1.jpg
   📷 foto_ruim2.jpg
   📷 ...
```

**Dicas importantes:**
- ✅ Coloque pelo menos **10 imagens** em cada pasta (quanto mais, melhor!)
- ✅ Use imagens representativas do que você quer/não quer
- ✅ Varie os tipos de imagens (diferentes ângulos, iluminação, etc)
- ❌ Não coloque imagens muito parecidas entre si

### Passo 2: Execute o aplicativo

```bash
python main.py
```

### Passo 3: Treine a IA

1. Clique no botão **"🧠 Train AI"**
2. Leia as instruções e clique em **OK**
3. Selecione a pasta com **IMAGENS DESEJADAS** (boas)
4. Selecione a pasta com **IMAGENS INDESEJADAS** (ruins)
5. Aguarde o treinamento (pode levar alguns minutos)

### Passo 4: Veja os resultados

Após o treinamento, você verá:
- ✅ Novos pesos otimizados
- 📊 Importância de cada característica
- 💾 Arquivo `trained_model.json` salvo

**Os novos pesos já estão ativos!** Agora é só usar normalmente:
1. Clique em **"Select Image Folder"**
2. Clique em **"Analyze Photos"**
3. A IA vai usar seus critérios personalizados!

### Passo 5: Reutilizar o modelo

Para usar o modelo treinado novamente:
1. Clique em **"📂 Load Model"**
2. Selecione o arquivo `trained_model.json`
3. Pronto! Os pesos personalizados estão ativos.

---

## 💻 Método 2: Linha de Comando

Se preferir, você pode treinar via terminal:

```bash
python trainer.py ./images_wanted ./images_not_wanted
```

Isso vai:
1. Analisar todas as imagens nas duas pastas
2. Treinar o modelo
3. Salvar em `trained_model.json`
4. Mostrar os novos pesos no terminal

Depois, use o botão **"📂 Load Model"** no aplicativo para carregar o modelo.

---

## 🔍 O que a IA Aprende?

A IA analisa as diferenças entre suas imagens boas e ruins para otimizar:

- **Technical Quality** (Qualidade técnica)
  - Nitidez da imagem
  - Iluminação adequada
  - Contraste
  - Saturação de cores

- **YOLO Detection** (Detecção de objetos)
  - Pessoas trabalhando
  - Escadas (roofing)
  - Trucks
  - Equipamentos

- **Composition** (Composição)
  - Linhas arquitetônicas
  - Ridge lines
  - Estrutura da foto

- **Wide Angle** (Ângulo amplo)
  - Visão panorâmica
  - Contexto da obra
  - Enquadramento aberto

- **Resolution** (Resolução)
  - Qualidade da imagem
  - Megapixels

- **Social Media Fit** (Adequação para redes sociais)
  - Aspect ratio ideal
  - Dimensões para Instagram/Facebook

---

## 📊 Exemplo de Resultado

Após o treinamento, você verá algo assim:

```
✅ TREINAMENTO CONCLUÍDO!

📊 NOVOS PESOS OTIMIZADOS:
  • technical_quality: 0.312
  • yolo_detection: 0.245
  • composition: 0.189
  • wide_angle: 0.156
  • resolution: 0.067
  • social_media: 0.031

💾 Modelo salvo em: trained_model.json
```

Isso significa que, baseado nos seus exemplos:
- A IA vai priorizar **qualidade técnica** (31.2%)
- Depois **detecção de objetos** (24.5%)
- E assim por diante...

---

## 🔄 Re-treinar a IA

Você pode treinar quantas vezes quiser!

1. Adicione mais exemplos nas pastas
2. Execute o treinamento novamente
3. O modelo será atualizado com suas novas preferências

Cada novo treinamento **sobrescreve** o anterior, então guarde versões diferentes se quiser comparar.

---

## 💡 Dicas para Melhor Treinamento

### ✅ Boas Práticas

1. **Quantidade**: Use pelo menos 10-20 imagens em cada pasta
2. **Variedade**: Inclua diferentes tipos de fotos que você quer/não quer
3. **Clareza**: Seja consistente no que você considera bom/ruim
4. **Atualização**: Re-treine periodicamente com novos exemplos

### ⚠️ Evite

1. ❌ Poucas imagens (menos de 5 em cada pasta)
2. ❌ Imagens muito parecidas entre si
3. ❌ Critérios inconsistentes (misturar estilos muito diferentes)
4. ❌ Imagens corrompidas ou de baixíssima qualidade

---

## 🆘 Solução de Problemas

### Erro: "Arquivo trainer.py não encontrado"
- Certifique-se de que `trainer.py` está na mesma pasta que `main.py`

### Erro: "No module named 'sklearn'"
- Execute: `pip install scikit-learn`

### Treinamento muito lento
- Normal! O YOLO precisa processar cada imagem
- Para 20 imagens, espere 2-5 minutos

### Resultados estranhos após treinamento
- Verifique se você tem exemplos suficientes
- Certifique-se de que os critérios são consistentes
- Tente adicionar mais imagens variadas

---

## 📞 Suporte

Se tiver dúvidas ou problemas, verifique:
1. Todas as dependências estão instaladas (`pip install -r requirements.txt`)
2. As pastas de imagens existem e têm imagens válidas
3. O arquivo `yolov8n.pt` foi baixado corretamente

Bom treinamento! 🚀
