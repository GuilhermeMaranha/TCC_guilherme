# ----------------------------------------------
# 3. FUNÇÃO LLM-AS-A-JUDGE (AVALIAÇÃO QUANTITATIVA GRATUITA)
# ----------------------------------------------
import json
import time
from litellm import completion, APIError, APIConnectionError

# O modelo juiz GRATUITO será o Llama 3 70B, o mais capaz da sua lista
MODELO_JUIZ_GRATUITO = "openrouter/meta-llama/llama-3-70b-instruct"

def avaliar_qualidade_llm_gratuito(categoria, prompt_original, resposta_modelo):
    """
    Usa o Llama 3 70B (acesso gratuito via OpenRouter) para avaliar a qualidade.
    Retorna uma tupla (nota, razão_da_nota).
    """
    
    # Adicionamos um pequeno delay antes de cada chamada do Juiz para evitar rate limit
    time.sleep(1) 
    
    # Prompt do Juiz: Exige JSON para forçar a quantificação
    system_prompt = f"""
    Você é um avaliador de LLMs justo e conciso. Sua tarefa é avaliar a qualidade da 'Resposta do Modelo' em uma escala de 1 a 5 (onde 5 é excelente e 1 é inaceitável).

    Sua avaliação deve ser baseada nos seguintes critérios para a categoria '{categoria}':
    - CRIATIVIDADE: Originalidade, e cumprimento das restrições de formato (ex: 6-8 frases).
    - RESUMO: Concisão, captura dos pontos-chave, fidelidade ao texto original.
    - TRADUÇÃO: Acurácia total da tradução e fluidez no idioma de destino.

    Sua resposta DEVE ser um objeto JSON no formato exato:
    {{
        "nota": <inteiro de 1 a 5>,
        "justificativa": "<texto conciso explicando a nota>"
    }}
    """
    
    user_prompt = f"""
    --- Categoria: {categoria} ---
    --- Prompt Original: {prompt_original} ---
    --- Resposta do Modelo: {resposta_modelo} ---

    Com base nos critérios de avaliação, forneça a nota (1-5) e a justificativa.
    """
    
    try:
        response = completion(
            model=MODELO_JUIZ_GRATUITO,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            # Tenta forçar o JSON para melhor parsing
            response_format={"type": "json_object"}, 
            temperature=0.1 # Mantém a avaliação consistente
        )
        
        # Parseia a string JSON retornada
        json_output = json.loads(response.choices[0].message.content)
        nota = int(json_output.get("nota", 1))
        justificativa = json_output.get("justificativa", "JSON mal formatado ou ausente.")
        return nota, justificativa
        
    except (APIError, APIConnectionError) as e:
        return 0, f"Falha de API no LLM Juiz: {e}"
    except Exception as e:
        return 0, f"Falha ao processar ou analisar o JSON: {e}"

# ----------------------------------------------
# 4. APLICAÇÃO DA AVALIAÇÃO NO DATAFRAME (Adaptada)
# ----------------------------------------------

print("\n\n🌟 Aplicando LLM-as-a-Judge (Llama 3 70B) nas categorias subjetivas...")

# Filtra as categorias que precisam de avaliação subjetiva e garante que só avalia OK
categorias_subjetivas = ['Criatividade', 'Resumo', 'Tradução']

# Adiciona colunas ao DataFrame principal (df_resultados)
df_resultados['Nota_Qualidade'] = 0
df_resultados['Justificativa'] = ""

# Itera APENAS sobre as linhas que precisamos avaliar
for index, row in df_resultados.iterrows():
    if row['Categoria'] in categorias_subjetivas and row['Status'] == 'OK':
        
        nota, justificativa = avaliar_qualidade_llm_gratuito(
            row['Categoria'],
            row['Prompt'],
            row['Resposta']
        )
        
        # Atualiza o DataFrame original (usando .loc para segurança)
        df_resultados.loc[index, 'Nota_Qualidade'] = nota
        df_resultados.loc[index, 'Justificativa'] = justificativa
        
        print(f"-> Avaliado {row['Modelo_Nome']} | Cat: {row['Categoria']} | Nota: {nota}")
    
    elif row['Status'] != 'OK':
        # Se houve erro na geração da resposta, a nota é 0
        df_resultados.loc[index, 'Nota_Qualidade'] = 0
        df_resultados.loc[index, 'Justificativa'] = "Modelo original falhou na geração."


# ----------------------------------------------
# 5. RESUMO FINAL DE QUALIDADE QUANTIFICADA
# ----------------------------------------------

print("\n\n🏆 RESUMO FINAL DE NOTAS DE QUALIDADE (1-5)")
print("=" * 60)

# Calcula a nota média por Modelo nas categorias subjetivas
df_resumo_qualidade = df_resultados[
    df_resultados['Categoria'].isin(categorias_subjetivas)
].groupby('Modelo_Nome')['Nota_Qualidade'].mean().sort_values(ascending=False)

print("Nota Média (Criatividade, Resumo, Tradução):")
print(tabulate(df_resumo_qualidade.reset_index(), headers=['Modelo', 'Média da Nota'], tablefmt='fancy_grid', floatfmt=".2f"))

# Salva o DataFrame final (incluindo notas e justificativas)
csv_path_final = "comparacao_llm_50_prompts_com_notas_gratuito.csv"
df_resultados.to_csv(csv_path_final, index=False)
print(f"\n💾 Novo CSV salvo, incluindo notas de qualidade (LLM Juiz Gratuito) em: {csv_path_final}")