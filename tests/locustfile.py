from locust import HttpUser, between, task


class Passageiro(HttpUser):
    wait_time = between(1, 3)
    stop = "P510105"

    @task(5)
    def previsoes(self):
        self.client.get(f"/paradas/{self.stop}/previsoes", name="/paradas/{id}/previsoes")

    @task(1)
    def busca(self):
        self.client.get("/paradas", params={"q": self.stop})
