# Alertas (Publicação, seção 3 item 6)
- MAE ou feedback negativo +30% na semana: `chegabus.monitor.check_alerts` (log WARNING no container `jobs`).
- Ciclo de ingestão > 10 s: `check_alerts` (p95 diário) e `chegabus_ingest_cycle_seconds` no Prometheus.
- API fora do ar: UptimeRobot (externo) em /health.
