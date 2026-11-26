import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def kontrollera_data(df):
    """
    Visar information om datasetet.

    Parametrar:
        df: Datasetet som ska kontrolleras.
    """
    print("Antal rader och kolumner:", df.shape)

    print("\nDatatyper:")
    print(df.dtypes)

    print("\nSaknade värden:")
    print(df.isna().sum())


def berakna_sjukdomsandel(df):
    """
    Beräknar andelen personer med sjukdom i procent.

    Parametrar:
        df: Datasetet som ska analyseras.

    Returnerar:
        Andelen personer med sjukdom i procent.
    """
    andel = df["disease"].mean() * 100
    return andel


class HealthAnalyzer:
    """
    En klass som samlar olika analyser och diagram för hälsostudien.
    """

    def __init__(self, data):
        """
        Sparar datasetet i objektet.

        Parametrar:
            data: Datasetet som ska analyseras.
        """
        self.data = data.copy()

    def beskrivande_statistik(self):
        """
        Visar beskrivande statistik för utvalda kolumner.
        """
        kolumner = [
            "age",
            "height",
            "weight",
            "systolic_bp",
            "cholesterol"
        ]

        return self.data[kolumner].describe()

    def plot_blodtryck_mot_alder(self):
        """
        Skapar ett punktdiagram över ålder och systoliskt blodtryck.
        """
        plt.figure(figsize=(8, 5))

        plt.scatter(
            self.data["age"],
            self.data["systolic_bp"],
            alpha=0.6
        )

        plt.title("Samband mellan ålder och systoliskt blodtryck")
        plt.xlabel("Ålder")
        plt.ylabel("Systoliskt blodtryck (mmHg)")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    def sjukdom_per_grupp(self, grupp):
        """
        Beräknar sjukdomsandel för olika grupper.

        Parametrar:
            grupp: Kolumnen som grupperna ska delas efter,
                   till exempel sex eller smoker.

        Returnerar:
            Sjukdomsandel i procent för varje grupp.
        """
        resultat = self.data.groupby(grupp)["disease"].mean() * 100
        return resultat

    def plot_sjukdom_per_grupp(self, grupp):
        """
        Skapar ett stapeldiagram över sjukdomsandel per grupp.

        Parametrar:
            grupp: Kolumnen som grupperna ska delas efter.
        """
        resultat = self.sjukdom_per_grupp(grupp)

        resultat.plot(kind="bar", figsize=(7, 5))

        plt.title(f"Andel med sjukdom per {grupp}")
        plt.xlabel(grupp)
        plt.ylabel("Andel med sjukdom (%)")
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.show()

    def skapa_regressionsmodell(self):
        """
        Tränar en multipel linjär regressionsmodell.

        Modellen använder ålder, längd, vikt, kolesterol,
        kön och rökning för att förutsäga systoliskt blodtryck.

        Returnerar:
            En dictionary med modellen, testdata, förutsägelser
            och mått för modellens resultat.
        """
        X = self.data[
            [
                "age",
                "height",
                "weight",
                "cholesterol",
                "sex",
                "smoker"
            ]
        ]

        y = self.data["systolic_bp"]

        kategoriska_kolumner = ["sex", "smoker"]

        forberedelse = ColumnTransformer(
            transformers=[
                (
                    "kategorisk",
                    OneHotEncoder(handle_unknown="ignore"),
                    kategoriska_kolumner
                )
            ],
            remainder="passthrough"
        )

        modell = make_pipeline(
            forberedelse,
            LinearRegression()
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        modell.fit(X_train, y_train)

        forutsagelse = modell.predict(X_test)

        resultat = {
            "modell": modell,
            "X_test": X_test,
            "y_test": y_test,
            "forutsagelse": forutsagelse,
            "R2": r2_score(y_test, forutsagelse),
            "MAE": mean_absolute_error(y_test, forutsagelse),
            "RMSE": mean_squared_error(y_test, forutsagelse) ** 0.5
        }

        return resultat

    def plot_verkligt_mot_forutsagt(self, y_test, forutsagelse):
        """
        Jämför verkliga blodtrycksvärden med modellens förutsägelser.

        Parametrar:
            y_test: De verkliga blodtrycksvärdena.
            forutsagelse: Modellens förutsagda blodtrycksvärden.
        """
        plt.figure(figsize=(7, 5))

        plt.scatter(y_test, forutsagelse, alpha=0.6)

        min_varde = min(y_test.min(), forutsagelse.min())
        max_varde = max(y_test.max(), forutsagelse.max())

        plt.plot(
            [min_varde, max_varde],
            [min_varde, max_varde],
            linestyle="--"
        )

        plt.title("Verkligt och förutsagt blodtryck")
        plt.xlabel("Verkligt blodtryck (mmHg)")
        plt.ylabel("Förutsagt blodtryck (mmHg)")
        plt.grid(True)
        plt.tight_layout()
        plt.show()