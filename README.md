# Bank-Marketing-Campaign-Prediction-Using-Machine-Learning

Aplicação web que prevê se um cliente de banco irá aderir a um depósito a prazo (term deposit), com base em dados de campanhas de marketing bancário. O projeto utiliza um modelo de machine learning treinado sobre o [Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing), servido através de uma aplicação Flask com interface web simples e intuitiva.

O usuário preenche um formulário com as características do cliente (idade, profissão, estado civil, escolaridade, saldo bancário, histórico de contatos de campanhas anteriores, entre outros) e recebe como resposta a previsão do modelo: se o cliente tende a **subscrever** ou **não subscrever** o depósito a prazo.

## Funcionalidades

- Interface web para entrada de dados do cliente
- Pré-processamento automático (one-hot encoding) das variáveis categóricas, replicando o mesmo tratamento usado no treinamento do modelo
- Predição em tempo real usando um modelo de classificação previamente treinado (`model.pkl`)
- Página de resultado indicando a previsão de forma clara

## Tecnologias

- Python
- Flask
- Pandas
- Scikit-learn (treinamento do modelo)

## Análise dos Dados

Antes do treinamento do modelo, foi realizada uma etapa de análise exploratória dos dados (EDA) para entender o comportamento das variáveis e sua relação com a variável alvo (adesão ao depósito a prazo). Essa etapa incluiu:

- Verificação de valores ausentes e inconsistências nos dados
- Análise da distribuição das variáveis numéricas (idade, saldo, duração de contato, entre outras)
- Análise de frequência das variáveis categóricas (profissão, estado civil, escolaridade, etc.)
- Avaliação do desbalanceamento das classes da variável alvo
- Identificação de correlações entre variáveis e possíveis outliers
- Tratamento das variáveis categóricas por meio de one-hot encoding, preparando os dados para o treinamento do modelo

Essa análise orientou as decisões de pré-processamento e seleção de features utilizadas no treinamento do modelo final.

## Inspiração

Este projeto foi inspirado no repositório [Loan Eligibility Prediction Web App](https://github.com/MohamedKhalidLx/Loan-Eligibility-Prediction-Web-App), de Mohamed Khalid, que aplica uma abordagem semelhante para previsão de elegibilidade de empréstimo.
