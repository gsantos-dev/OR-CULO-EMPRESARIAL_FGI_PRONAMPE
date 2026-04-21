# ORÁCULO Empresarial

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Azure OpenAI](https://img.shields.io/badge/Azure-OpenAI-blue)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20DB-orange)
![MLflow](https://img.shields.io/badge/MLflow-Observability-purple)
![Status](https://img.shields.io/badge/Status-Production-success)

Sistema corporativo de **RAG híbrido para consulta normativa de crédito**, com integração ao **Microsoft Teams**, **Azure OpenAI**, **Qdrant**, **MLflow** e **Power Automate**, desenvolvido para apoiar analistas com **respostas rastreáveis, determinísticas e auditáveis**.

---

# Visão Geral

O **ORÁCULO Empresarial** foi desenvolvido para resolver um problema real de negócio:
a dificuldade de consulta rápida e confiável a documentos normativos de crédito.

Analistas da área de risco precisam consultar documentos extensos, técnicos e sujeitos a frequentes atualizações.
Esse processo manual gera:

* perda de produtividade
* risco de interpretação incorreta
* ausência de rastreabilidade
* baixa escalabilidade operacional

O ORÁCULO resolve isso com uma arquitetura **RAG híbrida**, combinando:

* busca semântica vetorial
* busca léxica por palavras-chave
* geração controlada via LLM
* rastreamento completo com observabilidade

Tudo isso integrado ao ambiente corporativo via **Microsoft Teams**.

---

# Arquitetura da Solução

O fluxo operacional funciona em 3 camadas:

1. **Entrada via Teams**

   * O usuário envia a pergunta no Microsoft Teams

2. **Processamento RAG**

   * O sistema processa a consulta via BM25 + embeddings vetoriais

3. **Resposta auditável**

   * A resposta retorna ao Teams com base documental rastreável

```text
Microsoft Teams
      ↓
Power Automate
      ↓
Pipeline RAG Híbrido
      ↓
Azure OpenAI + Qdrant
      ↓
Resposta rastreável no Teams
```

---

# Stack Tecnológica

## IA e RAG

* Python
* LangChain
* Azure OpenAI
* Qdrant
* BM25 Retriever

## Observabilidade

* MLflow

## Integração Corporativa

* Microsoft Teams
* Power Automate
* OneDrive

## Processamento de Documentos

* Docling
* Markdown Splitters

---

# Pipeline Inteligente

O núcleo da solução utiliza **retrieval híbrido**, combinando:

## 1. Busca Vetorial

Utiliza embeddings via Azure OpenAI para capturar similaridade semântica.

## 2. Busca BM25

Recupera termos técnicos específicos com alta precisão.

## 3. Ensemble Retriever

Combina os dois métodos com pesos distintos:

* Vetorial: **0.6**
* BM25: **0.4**

Isso garante alta precisão tanto para:

* perguntas semânticas
* siglas técnicas
* resoluções normativas
* consultas ambíguas

---

# Diferenciais Técnicos

## Respostas Determinísticas

Uso de temperatura baixa para reduzir variação e evitar inconsistências.

## Zero Hallucination Design

O modelo responde **apenas com base nos documentos recuperados**.

## Observabilidade Completa

Cada consulta gera métricas de:

* latência
* tokens
* custo
* relevância
* fallback

## Auditabilidade

Toda resposta pode ser rastreada até a origem documental.

## Integração Corporativa

Sem necessidade de interface web externa, operando dentro do ecossistema Microsoft.

---

# Observabilidade com MLflow

Cada consulta registra:

* tokens consumidos
* tempo de resposta
* custo estimado
* chunks recuperados
* relevância
* fallback acionado

Isso permite:

* auditoria operacional
* controle de custo
* monitoramento de qualidade
* evolução contínua do sistema

---

# Casos de Uso

O ORÁCULO pode ser utilizado para:

* consulta normativa de crédito
* apoio à análise de risco
* interpretação assistida de normativos
* centralização de conhecimento técnico
* automação de suporte interno

---

# Segurança e Governança

A arquitetura foi desenhada para respeitar requisitos corporativos:

* respostas restritas ao contexto recuperado
* rastreabilidade das respostas
* controle de custos
* observabilidade operacional
* integração com ambiente corporativo existente

---

# Resultados Esperados

* redução do tempo de consulta normativa
* aumento de produtividade analítica
* redução de erros de interpretação
* maior padronização nas respostas
* maior governança operacional

---

# Roadmap

Próximas evoluções planejadas:

* re-ranking com cross-encoder
* feedback loop dos analistas
* expansão para novos normativos
* avaliação automatizada de qualidade
* melhoria de classificação documental

---

# Estrutura do Projeto

```bash
src/
 ┣ ingestion/
 ┣ retrieval/
 ┣ monitoring/
 ┣ observability/
 ┗ integrations/
```

---

# Status do Projeto

**Em desenvolvimento contínuo**, com arquitetura funcional orientada a:

* escalabilidade
* rastreabilidade
* governança
* confiabilidade operacional

---

# Autor

**Guilherme Santos Pereira**

Projeto desenvolvido como estudo aplicado de **Engenharia de IA Corporativa**, com foco em:

* RAG
* Observabilidade
* Integração empresarial
* Arquitetura de IA aplicada
