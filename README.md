## Passo a passo para rodar o chatbot:

* Rodar um `git clone https://github.com/Erlanoep13/Jogos-Abertos-IF-RAG`
* Dentro da pasta do projeto, rodar um `python -m venv venv` para criar o ambiente de desenvolvimento
* Ativar a venv com `.\venv\Scripts\Activate.ps1` || `venv\Scripts\activate` || `source venv/bin/activate`
* Instalar as dependências com `pip install -r requirements.txt`
* Criar um arquivo .env
* Copiar o conteúdo de .env.example e colar dentro da nova .env
* Substituir o valor de exemplo pela sua chave real gerada no Playground do Groq e a do Google
* Rodar o comando `python main.py`