#!/usr/bin/env python3
"""
Script para deletar arquivos obsoletos com segurança
"""

import os
import shutil

# Criar pasta de backup
BACKUP_DIR = "arquivos_obsoletos_backup"

# Arquivos para deletar
arquivos_para_deletar = [
    # Backups e versões antigas
    'app_ANTIGO_backup.py',
    'app_NOVO.py',

    # Scripts antigos de treinamento
    'train_semana_4_corrigido.py',
    'train_semana_8_corrigido.py',
    'train_semana_4_simple.py',
    'train_semana_8_simple.py',
    'model_training_with_pickle.py',

    # Arquivos de pré-processamento não usados
    'pre_processamento.py',
    'label_encoders_semana_4.pkl',
    'label_encoders_semana_8.pkl',
    'preprocessing_params_semana_4.pkl',
    'preprocessing_params_semana_8.pkl',

    # Apps antigos
    'xgboost_streamlit_app.py',
    'xgboost_streamlit_app1.py',

    # Arquivos de teste antigos
    'ejemplo_semana_4.csv',
    'ejemplo_semana_8.csv',
    'teste_completo_semana4.csv',
    'teste_lotes_semana4.csv',
]

print("=" * 80)
print("LIMPEZA DE ARQUIVOS OBSOLETOS")
print("=" * 80)

# Criar diretório de backup
if not os.path.exists(BACKUP_DIR):
    os.makedirs(BACKUP_DIR)
    print(f"\n✅ Diretório de backup criado: {BACKUP_DIR}")
else:
    print(f"\n📁 Usando diretório de backup existente: {BACKUP_DIR}")

print("\n🔄 Movendo arquivos para backup...")
print("-" * 80)

arquivos_movidos = 0
arquivos_nao_encontrados = 0
tamanho_total = 0

for arquivo in arquivos_para_deletar:
    if os.path.exists(arquivo):
        tamanho = os.path.getsize(arquivo)
        tamanho_total += tamanho

        # Mover para backup
        destino = os.path.join(BACKUP_DIR, arquivo)
        shutil.move(arquivo, destino)

        print(f"✓ {arquivo:<40} ({tamanho/1024:.2f} KB)")
        arquivos_movidos += 1
    else:
        print(f"✗ {arquivo:<40} (não encontrado)")
        arquivos_nao_encontrados += 1

print("\n" + "=" * 80)
print("📊 RESUMO DA LIMPEZA:")
print("=" * 80)
print(f"Arquivos movidos para backup: {arquivos_movidos}")
print(f"Arquivos não encontrados: {arquivos_nao_encontrados}")
print(f"Espaço liberado: {tamanho_total / 1024:.2f} KB")
print(f"\n📁 Backup salvo em: {BACKUP_DIR}/")
print("\n⚠️  IMPORTANTE: Os arquivos foram MOVIDOS (não deletados) para segurança.")
print(f"   Se tudo funcionar corretamente, você pode deletar a pasta '{BACKUP_DIR}'")

print("\n✅ LIMPEZA CONCLUÍDA!")
print("=" * 80)
