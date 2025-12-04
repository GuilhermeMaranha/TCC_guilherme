# ----------------------------------------------
# 1. INSTALAÇÃO DE DEPENDÊNCIAS
# ----------------------------------------------
print("Instalando bibliotecas...")
# Adicionando pandas para análise de dados estruturada
!pip install litellm tabulate pandas
print("Instalação concluída.")


# ----------------------------------------------
# 2. IMPORTAÇÕES E CONFIGURAÇÃO DE CHAVES
# ----------------------------------------------
import os
import time
import pandas as pd
from litellm import completion, APIError, APIConnectionError
from tabulate import tabulate

# 🔑 SUA CHAVE DO OPENROUTER (JÁ CONFIGURADA)
# Reutilizando a chave que funcionou
OPENROUTER_API_KEY = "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" 
os.environ["OPENROUTER_API_KEY"] = OPENROUTER_API_KEY

# --- Mapeamento de Modelos ---
MODELOS_TESTE = {
    "Llama-3-70B": "openrouter/meta-llama/llama-3-70b-instruct",
    "Mixtral-8x7B": "openrouter/mistralai/mixtral-8x7b-instruct",
    "Llama-3-8B": "openrouter/meta-llama/llama-3-8b-instruct",
    "Mistral-7B": "openrouter/mistralai/mistral-7b-instruct-v0.2" 
}


# ----------------------------------------------
# 3. DICIONÁRIO DE PROMPTS (50 Prompts)
# ----------------------------------------------

PROMPTS = {
    "Criatividade": [
        "Escreva uma fábula (6–8 frases) sobre a amizade entre um rio e uma ponte.",
        "Crie um poema livre (8–12 versos) sobre o pôr do sol visto de um ônibus.",
        "Microficção (até 120 palavras): conserto emergencial em estação espacial.",
        "Carta de desculpas humorística de um despertador ao dono.",
        "Reescreva João e o Pé de Feijão em cenário cyberpunk (1 parágrafo).",
        "Diálogo (8 falas) entre um jardineiro e uma IA que não entende 'crescer'.",
        "Final alternativo de Chapeuzinho: o lobo vira aliado (1 parágrafo).",
        "Descrição turística de uma cidade subaquática (1 parágrafo).",
        "Crônica (5–7 frases) sobre perder o último ônibus numa noite chuvosa.",
        "Slogan e jingle (2 linhas) para um guarda-chuva indestrutível.",
    ],
    "Q&A Factual": [
        "Quem foi o primeiro presidente do Brasil?",
        "Qual é a capital da França?",
        "Em que ano o ser humano pisou na Lua pela primeira vez?",
        "Quem escreveu 'Dom Quixote'?",
        "Qual elemento químico tem símbolo 'O'?",
        "Quem pintou a 'Mona Lisa'?",
        "Em que continente fica o Egito?",
        "Qual oceano é o maior do planeta?",
        "Quem descobriu o Brasil segundo a história tradicional?",
        "Qual é o número atômico do hidrogênio?",
    ],
    "Matemática": [
        "Calcule 25 + 37.",
        "Calcule 12 × 8.",
        "Calcule 144 ÷ 12.",
        "Qual é a raiz quadrada de 81?",
        "Calcule 15^2.",
        "Calcule 200 − 157.",
        "Resolva (8 + 2) × 5.",
        "Calcule 100 ÷ (4 + 1).",
        "Resolva 7 × (9 − 4).",
        "Quanto é 50% de 300?",
    ],
    "Resumo": [
        "Resuma em 3–4 frases: reciclagem reduz extração, economiza energia e diminui poluição; coleta seletiva eficaz reduz aterros e gera empregos verdes; reduzir e reutilizar têm impacto maior que reciclar.",
        "Resuma em 3–4 frases: carros elétricos crescem; desafios de recarga, origem da energia e reciclagem de baterias; baterias de estado sólido como avanço.",
        "Resuma em 3–4 frases: Revolução Francesa (1789–1799), fim de privilégios feudais, fases como o Terror, ascensão de Napoleão, Declaração dos Direitos do Homem.",
        "Resuma em 3–4 frases: visibilidade ponta a ponta nas cadeias reduz rupturas; IoT e preditivo antecipam falhas; governança e capacitação são cruciais.",
        "Resuma em 3–4 frases: overfitting em ML; regularização, cross-validation e early stopping; dados diversos e limpos são essenciais.",
        "Resuma em 3–4 frases: fotossíntese converte luz em energia química; cloroplastos e clorofila; fatores luz, CO2 e temperatura afetam taxa.",
        "Resuma em 3–4 frases: trabalho remoto; flexibilidade e isolamento; modelos híbridos e colaboração assíncrona; métricas por resultado.",
        "Resuma em 3–4 frases: MFA combina algo que você sabe, tem ou é; reduz fraudes; FIDO/passkeys equilibram segurança e UX.",
        "Resuma em 3–4 frases: ciclo da água (evaporação, condensação, precipitação, escoamento); impacto humano; gestão de bacias.",
        "Resuma em 3–4 frases: startups de clima e descarbonização; regulação e preço de carbono; medição e verificação de impacto.",
    ],
    "Tradução": [
        "Traduza para inglês: 'O conhecimento é poder.'",
        "Traduza para espanhol: 'Eu gosto de estudar ciência.'",
        "Traduza para francês: 'O sol está brilhando.'",
        "Traduza para alemão: 'A biblioteca está aberta.'",
        "Traduza para italiano: 'A vida é bela.'",
        "Traduza para inglês: 'Estou aprendendo programação.'",
        "Traduza para espanhol: 'Os livros são interessantes.'",
        "Traduza para francês: 'O gato dorme na cadeira.'",
        "Traduza para alemão: 'A música é importante para mim.'",
        "Traduza para italiano: 'O futuro pertence aos curiosos.'",
    ]
}


# ----------------------------------------------
# 4. FUNÇÃO DE EXECUÇÃO E COLETA DE DADOS
# ----------------------------------------------

def executar_comparacao(prompts_dict, modelos_dict):
    resultados = []
    total_calls = len(modelos_dict) * sum(len(p) for p in prompts_dict.values())
    call_count = 0
    
    start_time_total = time.time()
    
    print(f"\n🚀 Iniciando {total_calls} chamadas de API (50 prompts x 4 modelos)...")
    print("-" * 70)

    for categoria, lista_prompts in prompts_dict.items():
        print(f"\n---> Categoria: **{categoria}** ({len(lista_prompts)} prompts)")
        for i, prompt in enumerate(lista_prompts):
            print(f"  > Prompt {i+1}/{len(lista_prompts)}: {prompt[:80]}...")
            
            for modelo_nome_amigavel, model_name in modelos_dict.items():
                call_count += 1
                
                start_time = time.time()
                
                try:
                    # Chama a API usando LiteLLM
                    response = completion(
                        model=model_name,
                        messages=[{"role": "user", "content": prompt}],
                        request_timeout=120, 
                    )
                    
                    end_time = time.time()
                    tempo_total = end_time - start_time
                    content = response.choices[0].message.content
                    status = "OK"
                    
                except (APIError, APIConnectionError) as e:
                    end_time = time.time()
                    tempo_total = end_time - start_time
                    content = f"❌ ERRO de API: {e}"
                    status = "ERRO"
                    
                except Exception as e:
                    end_time = time.time()
                    tempo_total = end_time - start_time
                    content = f"❌ ERRO DESCONHECIDO: {e}"
                    status = "ERRO"
                
                # Armazena o resultado
                resultados.append({
                    "Categoria": categoria,
                    "Prompt": prompt,
                    "Modelo_Nome": modelo_nome_amigavel,
                    "Modelo_ID": model_name.split('/')[-1],
                    "Status": status,
                    "Tempo_s": tempo_total,
                    "Resposta": content.strip()
                })
                
                # Feedback de progresso
                if status == "OK":
                    print(f"    - {modelo_nome_amigavel} (OK): {tempo_total:.2f}s")
                else:
                    print(f"    - {modelo_nome_amigavel} (ERRO): {tempo_total:.2f}s")

    end_time_total = time.time()
    tempo_total_geral = end_time_total - start_time_total
    
    print("-" * 70)
    print(f"✅ Execução de {total_calls} chamadas concluída em {tempo_total_geral:.2f} segundos.")
    
    return pd.DataFrame(resultados)


# ----------------------------------------------
# 5. EXECUÇÃO E ANÁLISE FINAL
# ----------------------------------------------

# Executa o teste
df_resultados = executar_comparacao(PROMPTS, MODELOS_TESTE)

# Geração de Relatórios
print("\n\n📊 RESUMO DO DESEMPENHO MÉDIO (Tempo por Modelo e Categoria)")
print("=" * 70)

# Agrupa e calcula o tempo médio de execução por Modelo e Categoria
df_resumo_tempo = df_resultados.groupby(['Modelo_Nome', 'Categoria'])['Tempo_s'].mean().unstack(fill_value=0)

# Calcula o tempo médio total para cada modelo
df_resumo_tempo['Média Total'] = df_resumo_tempo.mean(axis=1)

# Formata o DataFrame para exibição
df_resumo_formatado = df_resumo_tempo.applymap(lambda x: f"{x:.2f}s")
df_resumo_formatado = df_resumo_formatado.sort_values(by='Média Total', ascending=True)

print(tabulate(df_resumo_formatado, headers='keys', tablefmt='fancy_grid'))


# ----------------------------------------------
# 6. EXPORTAÇÃO (Opcional, mas útil no Colab)
# ----------------------------------------------

# Salva o DataFrame completo em um arquivo CSV para análise manual
csv_path = "comparacao_llm_50_prompts.csv"
df_resultados.to_csv(csv_path, index=False)
print(f"\n💾 Todos os 200 resultados foram salvos em: {csv_path} (para análise detalhada).")

print("\n\n✅ PRONTO PARA ANÁLISE!")