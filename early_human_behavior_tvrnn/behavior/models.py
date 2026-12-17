from django.db import models


class Prediction(models.Model):
    video = models.FileField(upload_to="videos/")
    created = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Prediction {self.id}"