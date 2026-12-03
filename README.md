# ChegaBus BH — passo a passo para rodar (sem Docker)

**Não é necessário Docker.** Os comandos principais são para **Windows (PowerShell)**; há equivalentes para Linux/Mac.
Detalhes técnicos e mapa dos requisitos: `README_TECNICO.md`.

---

## 1. O que instalar

| Ferramenta | Obrigatória? | Para quê | Onde baixar |
|---|---|---|---|
| **Python 3.12** (3.10+ funciona) | Sim | Roda todo o projeto | https://www.python.org/downloads/ |
| **Navegador** (Chrome/Edge/Firefox) | Sim | Ver o site | já instalado |
| **VS Code** | Opcional | Editar arquivos | https://code.visualstudio.com/ |
| **Docker Desktop** | Só para publicar com dados reais | Sobe API, workers, banco e Redis juntos | https://www.docker.com/products/docker-desktop/ |

### Instalando o Python no Windows
1. Baixe o instalador em python.org.
2. **Marque a caixa "Add python.exe to PATH"** na primeira tela e clique em *Install Now*.
3. Feche e reabra o PowerShell e confirme:
   ```powershell
   python --version
   ```
   Deve aparecer `Python 3.12.x`. Se aparecer erro, tente `py --version` (e use `py` no lugar de `python` nos comandos abaixo).

**Linux (Ubuntu/Debian):** `sudo apt update && sudo apt install -y python3 python3-venv python3-pip libgomp1`
**Mac:** `brew install python libomp` (o `libomp` é exigido pelo LightGBM).

---

## 2. Preparar o projeto

Crie o ambiente virtual e instale as dependências (leva alguns minutos):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

> **Se o `Activate.ps1` for bloqueado** ("a execução de scripts foi desabilitada"), rode antes:
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` e tente de novo.
> Quando o ambiente estiver ativo, o prompt começa com `(.venv)`.

**Linux/Mac:** `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements-dev.txt`

> Toda vez que abrir um terminal novo, reative com `.venv\Scripts\Activate.ps1` (Windows) ou `source .venv/bin/activate` (Linux/Mac).

---

## 3. Rodar os testes automáticos

```powershell
pytest -q
```
Leva cerca de 2 minutos e deve terminar com algo como `53 passed`. (Ignore avisos/warnings.)

Outros comandos úteis de teste:

```powershell
pytest tests/test_unit.py -v          # testes unitários
pytest tests/test_model.py -v -s      # modelo de IA: baselines, calibração, robustez (-s mostra a melhora sobre o baseline)
pytest tests/test_cti.py -v           # integração CTI-01 a CTI-15 + monitoramento
pytest tests/test_api.py -v           # contratos da API (casos CTU de servidor)
pytest tests/test_retrain.py -v       # CTI-13: gate de promoção, rollback, arquivamento
pytest tests/test_review.py -v -s     # front-end, loaders, cobertura de dados, walk-forward, frota de pico
pytest -k cti08 -v                    # um caso específico
pytest -x -q                          # para no primeiro erro
```

---

## 4. Ver o sistema funcionando (demonstração local)

Um único comando cria os dados sintéticos, treina o modelo, reproduz um "ao vivo" simulado e sobe o site:

```powershell
python demo_local.py
```

Na **primeira execução** ele leva cerca de 1 minuto gerando dados e treinando (mostra `[1/3]`, `[2/3]`, `[3/3]`). Quando aparecer
`Abra http://localhost:8000`, abra esse endereço no navegador.

Cerca de 15 segundos depois aparece no terminal uma linha como:

```
>>> Já há previsões em tempo real. Busque a parada P925007 no site.
```

**O que testar no navegador:**
1. Digite o número da parada indicada (ou `P510105`) e clique em **Buscar** → toque na parada.
2. Veja o tempo estimado com margem ("cerca de 6 min, entre 4 e 9"), a lotação (Baixa/Média/Alta, com ícone e texto) e o selo **⚠ Estimativa por IA**.
3. Clique em **Previsão correta/incorreta** (o botão é desabilitado após o envio).
4. Digite um código inexistente (ex.: `99999999`) → mensagem "Parada não encontrada".
5. Linhas sem ônibus monitorado aparecem como **Horário programado** (borda tracejada).

Outras páginas: `http://localhost:8000/docs` (API interativa), `/health`, `/sobre`, `/metrics`.

Opções: `python demo_local.py --tick 0.3` (mais rápido) · `--port 8080` · `--reset` (apaga banco e modelo e recomeça).
Para encerrar: `Ctrl+C`.

### Testando a API pelo terminal (com o demo rodando; abra OUTRO PowerShell)

```powershell
Invoke-RestMethod "http://localhost:8000/health"
Invoke-RestMethod "http://localhost:8000/paradas?q=P510105"
Invoke-RestMethod "http://localhost:8000/paradas/P510105/linhas"
Invoke-RestMethod "http://localhost:8000/paradas/P510105/previsoes" | ConvertTo-Json -Depth 5
Invoke-RestMethod -Method Post "http://localhost:8000/feedback" -ContentType "application/json" `
  -Body '{"prediction_id":"teste","linha":"5101","correta":true}'
Invoke-RestMethod -Method Post "http://localhost:8000/paradas/proximas" -ContentType "application/json" `
  -Body '{"lat":-19.919,"lon":-43.9386,"raio_m":800}'
```
(Linux/Mac: use `curl`, por exemplo `curl http://localhost:8000/health`.)

### Teste de carga (opcional, CTI-11)
Com o demo rodando:
```powershell
locust -f tests/locustfile.py --host http://localhost:8000 --headless -u 50 -r 10 -t 1m
```
---

## 5. Problemas comuns

| Sintoma | Solução |
|---|---|
| `python` não é reconhecido | Reinstale marcando *Add to PATH*, ou use `py` |
| `Activate.ps1` bloqueado | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| `ModuleNotFoundError: chegabus` | Você não está na pasta do projeto; ou rode `$env:PYTHONPATH="."` |
| `ModuleNotFoundError: lightgbm` (ou outro) | O ambiente não está ativo ou faltou `pip install -r requirements-dev.txt` |
| Erro do LightGBM no Mac (`libomp`) | `brew install libomp` |
| Porta 8000 em uso | `python demo_local.py --port 8080` |
| Demo mostra só "Horário Programado" | Aguarde ~15 s após iniciar; ou a reprodução terminou e o relógio simulado parou (reinicie) |
| Dados estranhos após mudar o código | `python demo_local.py --reset` |

---

## 6. Usar com dados reais da BHTRANS (depois da demonstração)

As URLs do portal já estão preenchidas em `chegabus/config.py` (podem ser trocadas por variáveis de ambiente de mesmo nome, ex.: `$env:PBH_GTFS_URL="..."`):

| Dado | Situação |
|---|---|
| Tempo real (`temporeal.pbh.gov.br?param=C`) e layout `EV;HR;LT;LG;NV;VL;NL;DG;SV;DT` | **Confirmados** no portal e no dicionário de dados |
| Conversão de linhas (`bhtrans_bdlinha.csv`: `NumeroLinha;Linha;Nome`, latin-1) | **Confirmado** |
| GTFS convencional (`gtfsfiles.zip`, ~44 MB) | URL confirmada por catálogos externos (Mobility Database, mar/2026), **mas o dataset está marcado "desativado" no portal**: confirme se ainda é atualizado |
| Embarque por parada | **Um arquivo por mês**, sem URL "mais recente". Está configurado o de maio/2024: troque pelo mês vigente |
| Sobe/desce (`Fator_de_rotatividade`) | URL montada pelo ID do recurso (dump do CKAN), **não verificada** por download |

Sem Docker, rode cada parte em um PowerShell separado (com o ambiente ativo):

```powershell
$env:PILOT_LINES="5101,9250"            
python -m chegabus.jobs.sync_gtfs        
python -m chegabus.jobs.load_reference   # embarque + sobe/desce
python -m chegabus.ingestion             # coletor a cada 20 s
```