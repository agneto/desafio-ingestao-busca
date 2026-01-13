# Desafio MBA Engenharia de Software com IA - Full Cycle

Descreva abaixo como executar a sua solução.

1- suba o docker: docker compose up -d
Verifique se a porta 5432 esteja em uso, caso sim stop essa porta e suba novamente com o comando acima

2-rode o ingest.py (python3 src/ingest.py) para inserir os vetores do pdf no pgvector, rode apenas uma vez para não dá duplicatas.

3- Rode o chat.py através do comando no terminal: python3 src/chat.py na raiz do projeto e vc estará pronto para fazer perguntas pertinentes ao pdf.

