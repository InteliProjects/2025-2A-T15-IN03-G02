#!/usr/bin/env python3
"""
Script para analisar quais arquivos estão sendo usados
"""

import os
import glob

# Arquivos em uso pelo sistema ATUAL
arquivos_em_uso = {
    # App principal
    'app.py': 'Dashboard principal (ATIVO)',

    # Modelos treinados (ATUAIS)
    'xgb_model_semana_4_without_smote.pkl': 'Modelo semana 4 (NOVO - ATIVO)',
    'xgb_model_semana_8_without_smote.pkl': 'Modelo semana 8 (NOVO - ATIVO)',
    'colunas_treinadas_semana_4.pkl': 'Features semana 4 (NOVO - ATIVO)',
    'colunas_treinadas_semana_8.pkl': 'Features semana 8 (NOVO - ATIVO)',
    'metricas_semana_4.pkl': 'Métricas semana 4 (NOVO - ATIVO)',
    'metricas_semana_8.pkl': 'Métricas semana 8 (NOVO - ATIVO)',

    # Scripts de treinamento (NOVOS)
    'train_semana_4_NOVO.py': 'Script treinamento semana 4 (NOVO - MANTER)',
    'train_semana_8_NOVO.py': 'Script treinamento semana 8 (NOVO - MANTER)',

    # Dados
    'dados_pre_processados.csv': 'Dados pré-processados (NECESSÁRIO)',

    # Documentação
    'README_CORRECOES.md': 'Documentação das correções (MANTER)',
    'README_Dashboard.md': 'Documentação do dashboard (MANTER)',

    # Testes
    'testar_predicoes.py': 'Script de teste (ÚTIL - MANTER)',
    'teste_semana_4.csv': 'Arquivo de teste semana 4 (MANTER)',
    'teste_semana_8.csv': 'Arquivo de teste semana 8 (MANTER)',
}

# Arquivos OBSOLETOS que podem ser deletados
arquivos_obsoletos = {
    # Backups e versões antigas
    'app_ANTIGO_backup.py': 'Backup do app antigo (pode deletar após validação)',
    'app_NOVO.py': 'Versão intermediária (já copiado para app.py - DELETAR)',

    # Scripts antigos de treinamento
    'train_semana_4_corrigido.py': 'Script antigo INCORRETO (DELETAR)',
    'train_semana_8_corrigido.py': 'Script antigo INCORRETO (DELETAR)',
    'train_semana_4_simple.py': 'Script antigo (DELETAR)',
    'train_semana_8_simple.py': 'Script antigo (DELETAR)',
    'model_training_with_pickle.py': 'Script antigo (DELETAR)',

    # Arquivos de pré-processamento não usados
    'pre_processamento.py': 'Não usado pelo app.py (DELETAR se não for usado externamente)',
    'label_encoders_semana_4.pkl': 'Não usado pelos novos modelos (DELETAR)',
    'label_encoders_semana_8.pkl': 'Não usado pelos novos modelos (DELETAR)',
    'preprocessing_params_semana_4.pkl': 'Não usado pelos novos modelos (DELETAR)',
    'preprocessing_params_semana_8.pkl': 'Não usado pelos novos modelos (DELETAR)',

    # Apps antigos
    'xgboost_streamlit_app.py': 'App antigo (DELETAR)',
    'xgboost_streamlit_app1.py': 'App antigo (DELETAR)',

    # Arquivos de teste antigos
    'ejemplo_semana_4.csv': 'Exemplo antigo (pode deletar - temos teste_semana_4.csv)',
    'ejemplo_semana_8.csv': 'Exemplo antigo (pode deletar - temos teste_semana_8.csv)',
    'teste_completo_semana4.csv': 'Teste antigo (pode deletar)',
    'teste_lotes_semana4.csv': 'Teste antigo (pode deletar)',
}

print("=" * 80)
print("ANÁLISE DE ARQUIVOS - Frontend")
print("=" * 80)

print("\n✅ ARQUIVOS EM USO (MANTER):")
print("-" * 80)
for arquivo, descricao in sorted(arquivos_em_uso.items()):
    existe = '✓' if os.path.exists(arquivo) else '✗'
    print(f"{existe} {arquivo:<40} | {descricao}")

print("\n❌ ARQUIVOS OBSOLETOS (PODEM SER DELETADOS):")
print("-" * 80)
for arquivo, descricao in sorted(arquivos_obsoletos.items()):
    existe = '✓' if os.path.exists(arquivo) else '✗'
    print(f"{existe} {arquivo:<40} | {descricao}")

# Calcular tamanho
tamanho_total_obsoletos = 0
for arquivo in arquivos_obsoletos.keys():
    if os.path.exists(arquivo):
        tamanho_total_obsoletos += os.path.getsize(arquivo)

print(f"\n📊 ESTATÍSTICAS:")
print(f"Total de arquivos em uso: {len(arquivos_em_uso)}")
print(f"Total de arquivos obsoletos: {len(arquivos_obsoletos)}")
print(f"Espaço a ser liberado: {tamanho_total_obsoletos / 1024:.2f} KB")

print("\n" + "=" * 80)
