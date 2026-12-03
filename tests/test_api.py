# contratos da API correspondentes aos casos de interação
import pytest

from chegabus.api.main import AVISO_IA, MSG_FALLBACK

from .helpers import new_env
from .test_cti import api, busy_stop


class FakeGeo:
    def geocode(self, q):
        return (-19.9190, -43.9386) if "afonso" in q.lower() else None


@pytest.fixture
def genv(tmp_path, world, live_frames):
    f, t, _ = live_frames
    e = new_env(tmp_path, world["registry"], f, t, geocoder=FakeGeo())
    e.run(20)
    return e


def test_ctu01_address_search_sorted_by_distance(genv):
    r = genv.client.get("/paradas", params={"q": "Av. Afonso Pena, 1000"}).json()["paradas"]
    d = [p["distancia_m"] for p in r]
    assert r and d == sorted(d)


def test_ctu02_stop_code_valid_and_invalid(genv):
    ok = genv.client.get("/paradas", params={"q": "P510105"}).json()
    assert ok["paradas"][0]["stop_id"] == "P510105"
    bad = genv.client.get("/paradas", params={"q": "99999999"}).json()
    assert bad["paradas"] == [] and "não encontrada" in bad["mensagem"]
    assert genv.client.get("/paradas/XXXX/previsoes").status_code == 404


def test_ctu03_geolocation_far_away_gives_message(genv):
    r = genv.client.post("/paradas/proximas", json={"lat": -10.0, "lon": -50.0}).json()
    assert r["paradas"] == [] and r["mensagem"]


def test_ctu04_lines_of_stop(genv):
    r = genv.client.get("/paradas/P510105/linhas").json()["linhas"]
    assert {"linha": "5101", "sentido": 0} in r


def test_ctu05_06_07_eta_load_and_ai_notice(genv):
    stop = busy_stop(genv)
    r = api(genv, stop)
    rt = [i for i in r["previsoes"] if i["tempo_real"]]
    assert rt and r["aviso_ia"] == AVISO_IA
    for i in rt:
        lo, hi = i["intervalo_min"]
        assert lo <= i["eta_min"] <= hi and i["lotacao"] in ("Baixa", "Média", "Alta")


def test_ctu08_fallback_label_distinct(genv):
    genv.clock.t = genv.times[19].replace(hour=genv.times[19].hour) + (genv.times[19] - genv.times[0]) * 0
    from datetime import timedelta
    genv.clock.t = genv.times[19] + timedelta(minutes=5)
    r = api(genv, busy_stop(genv))
    assert r["mensagem"] == MSG_FALLBACK and all(i["aviso"] == MSG_FALLBACK for i in r["previsoes"])


def test_ctu10_no_login_required(genv):
    for url in ("/health", "/sobre", "/paradas?q=P510105", "/paradas/P510105/linhas", "/paradas/P510105/previsoes"):
        assert genv.client.get(url).status_code == 200
