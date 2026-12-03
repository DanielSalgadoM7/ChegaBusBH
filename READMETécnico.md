# ChegaBus BH — implementação em Python

ETA com intervalo de incerteza + lotação esperada para ônibus de BH, conforme os documentos de Arquitetura, Publicação/Roadmap e Plano de Testes.

## Execução rápida (dados sintéticos)
    pip install -r requirements-dev.txt
    pytest -q                      # 52 testes (CTI-01..15, modelo, API, retreino, revisão)
Produção/homologação: copie `.env.example` para `.env`, preencha as URLs da PBH e rode `docker compose up -d`.
Jobs manuais: `python -m chegabus.jobs.sync_gtfs`, `python -m chegabus.jobs.retrain`.

## Mapa arquitetura -> código
| Etapa | Módulo |
|---|---|
| 2 Ingestão (RF06, RNF02) | `ingestion/` (cliente PBH, validação, worker) |
| RF07 GTFS | `gtfs.py`, `jobs/sync_gtfs.py` (importação transacional; arquivo inválido mantém versão anterior) |
| 3 Preparação | `ml/segments.py` (map-matching, passagem a 30 m, tempo por segmento), `ml/speed_index.py` |
| 4 Treino/avaliação | `ml/models.py` (mediana hierárquica, LightGBM quantílico P10/P50/P90, classificador de lotação, calibração conformal por regional), `ml/train.py`, `ml/evaluation.py` |
| 5 Registro | `ml/registry.py` (versões, alias production/previous, rollback) |
| Gate | `ml/gate.py`, `jobs/retrain.py` |
| 6 Worker de IA (RF08) | `inference/worker.py`, `ml/predictor.py` (mesma função online e offline) |
| 7 API (RF01–05, RF09) | `api/main.py` |
| 9 Monitoramento | `monitor.py` (MAE, cobertura, feedback, PSI/KS, alertas, gatilhos) |
| Publicação | `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`, `scripts_smoke.py` |
| Testes | `tests/` (CTI no `test_cti.py`; seção 2 em `test_model.py`; CTU de servidor em `test_api.py`; carga em `locustfile.py`) |

## Suposições a confirmar
- **Layout do CSV de tempo real** (`EV;HR;LT;LG;NV;VL;NL;DG;SV;DT`), sentido 1/2 -> direction_id 0/1 e arquivo de conversão (`codigo;numero`): ajuste em `ingestion/pbh_client.py` se divergir.
- **Sobe/desce e embarque** (colunas em `db.survey`/`db.boarding`): loader a escrever quando o formato real for conhecido.
- Regionais: `REGIONAIS_CSV` (`linha,regional`); sem ele tudo é "GLOBAL".

## Front-end
`chegabus/api/static/` (HTML/CSS/JS puro, ~32 KB, PWA com service worker) é servido pela própria API em `/`. É a única parte que não é Python (o navegador exige JS). **Não foi testado em navegador** (sem Playwright/Lighthouse aqui); os testes só verificam servimento, tamanho (<2 MB) e presença dos elementos exigidos.

## Matriz de conformidade (revisão)
RF01–RF09, RNF01–RNF08, CTI-01..15: implementados e cobertos por teste automatizado. CTU-01..10: contrato de servidor testado; a parte visual está no front-end sem teste de navegador. CTU-11..15 (layout, Lighthouse 3G, campo, compreensão da IA, SUS) exigem navegador/pessoas: não executáveis aqui.

## Ainda não verificado / fora do pacote
- GRU: código e critério de substituição escritos (critério testado); o **treino da rede não foi executado** (sem PyTorch no ambiente).
- MLflow é opcional (espelha o registro de arquivos se `MLFLOW_TRACKING_URI` existir); não exercitado.
- PostgreSQL/PostGIS, Redis, Docker, Cloudflare, Oracle, R2 e `pg_dump` **não foram executados** (testes usam SQLite e cache em memória). O particionamento diário do Postgres não está implementado (há arquivamento em Parquet).
- Features do ETA seguem a Arquitetura (por segmento), não a lista do Plano de Testes (distância restante, atraso GTFS...).
- Backup, scheduler e jobs não têm teste automatizado (apenas importação).

## Observação sobre resultados
Os números vêm de dados **sintéticos**: o modelo ganha ~10% do melhor baseline (meta: 20%) e o atraso de GPS de 90 s degrada bastante o erro (reportado, não imposto). Reavalie com o histórico real da BHTRANS.
