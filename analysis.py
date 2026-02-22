import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, average_precision_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier


if __name__ == "__main__":

    # (0) Pfade und Konstanten definieren
    project_path = r'C:\Users\Tino\GitHub\TH-Assignment-DZ'
    filepath = os.path.join(project_path, r'bank+marketing\bank-additional\bank-additional\bank-additional-full.csv')
    output_path = os.path.join(project_path, 'output')

    # Output-Ordner erstellen, falls er nicht existiert
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    # (1) Einladen der Daten
    data = pd.read_csv(filepath, sep=';')

    # (2) Überblick über die Daten
    print(data.head)
    print(data.info())

    # (2.1) Überprüfen auf fehlende Werte
    print(data.isnull().sum())
    # Erkenntnis: keine numerischen fehlenden Werte, allerdings fehlende Werte in kategorischen Variablen, die mit "unknown" kodiert sind.
    # Wir betrachten diese Werte einfach als eigene Kategorie und entfernen sie nicht, da sie möglicherweise wichtige Informationen enthalten
    # Alternativ wäre es auch möglich, diese Werte zu entfernen oder durch die häufigste Kategorie zu ersetzen, aber das könnte zu Informationsverlust führen.

    # (2.2) Verteilung der Zielvariable 'y' - hat der Kunde ein Festgeld/Termingeld-Konto abgeschlossen?
    print(data['y'].value_counts(normalize=True))  # --> ca. 11% Ja, 89% Nein --> stark unausgeglichene Zielvariable

    # (2.3) Casten von 'y' in numerische Werte (0 und 1)
    data['y'] = data['y'].map({'yes': 1, 'no': 0})

    # (2.3) Definieren von kategorischen und numerischen Variablen
    cat_features = ['job', 'marital', 'education', 'default', 'housing', 'loan',
       'contact', 'month', 'day_of_week', 'poutcome']
    num_features = [c for c in data.columns if c not in cat_features and c != 'y']

    # (3) Grafische und deskriptive Analysen

    # (3.1) kategorische Variablen
    # kategorische Variablen auf Zeilen und Spalten in Subplots verteilen
    ncols = int(np.ceil(np.sqrt(len(cat_features))))
    nrows = int(np.ceil(len(cat_features) / ncols))

    # (3.1.1) Verteilung der Ausprägungen in den kategorischen Features
    # Ziel: Insbesondere Verteilung der Kategorien in den Features verstehen, bei großer Diskrepanz könnte
    # man auch sehen, ob eine Ausprägung stärker mit y=1 assoziiert ist. Dies wird stärker in 3.1.2 herausgearbeitet.

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = axes.flatten()

    for ax, col in zip(axes, cat_features):
        sns.histplot(
            data=data, x=col, hue="y", multiple="stack", shrink=0.8, discrete=True, ax=ax
        )

        ax.set_title(f"Histogramm nach {col}")
        ax.tick_params(axis="x", rotation=45)

    # leere Subplots ausblenden
    for i in range(len(cat_features), len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    plt.savefig(
        f'{os.path.join(output_path, "Dist_Cat")}.pdf', bbox_inches='tight'
    )  # Speichern der Grafik als PDF, bietet deutlich besser Qualität als PNG
    plt.show()

    plt.close()

    # (3.1.2) Bed. Wahrscheinlichkeit je Ausprägung einer kategorischen Variable, dass y=1 ist
    # Ziel: Verständnis ob Ausprägungen einer Kategorie besonders stark mit y=1 assoziert sind.
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = axes.flatten()

    for ax, col in zip(axes, cat_features):
        rate = data.groupby(col)["y"].mean().sort_values(ascending=False).reset_index()

        sns.barplot(data=rate, x=col, y="y", ax=ax)
        ax.set_title(f"P(y=1) nach {col}")
        ax.set_ylabel("Rate y=1")
        ax.tick_params(axis="x", rotation=45)

    # leere Subplots ausblenden
    for i in range(len(cat_features), len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    plt.savefig(
        f'{os.path.join(output_path, "Cat_Average_y")}.pdf', bbox_inches='tight'
    )  # Speichern der Grafik als PDF, bietet deutlich besser Qualität als PNG
    plt.show()

    plt.close()

    # (3.2) Verteilung der numerischen Variablen

    # numerische Variablen auf Zeilen und Spalten in Subplots verteilen
    ncols = int(np.ceil(np.sqrt(len(num_features))))
    nrows = int(np.ceil(len(num_features) / ncols))

    # (3.2.1) Verteilung der Ausprägungen in den numerischen Features
    # Ziel: Insbesondere Verteilung der Kategorien in den Features verstehen, bei großer Diskrepanz könnte
    # man auch sehen, ob eine Ausprägung stärker mit y=1 assoziiert ist. Dies wird stärker in 3.1.2 herausgearbeitet.
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = axes.flatten()

    for ax, col in zip(axes, num_features):
        sns.histplot(
            data=data, x=col, hue="y", multiple="stack", bins=50, ax=ax,
        )

        ax.set_title(f"Histogramm nach {col}")
        ax.tick_params(axis="x", rotation=45)

    # leere Subplots ausblenden
    for i in range(len(num_features), len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    plt.savefig(
        f'{os.path.join(output_path, "Dist_Num")}.pdf', bbox_inches='tight'
    )  # Speichern der Grafik als PDF, bietet deutlich besser Qualität als PNG
    plt.show()

    plt.close()

    # (3.2.2) Korrelationen zwischen den numerischen Variablen und der Zielvariable y
    # Ziel: Verständnis ob Ausprägungen einer Kategorie besonders stark mit y=1 assoziert sind und
    # ob Features selbst korreliert sind
    corr_matrix = data[num_features + ['y']].corr()
    print(corr_matrix)

    # Erkenntnisse: Korrelationen unter den Variablen(kombinationen) von euribor3m, emp.var.rate, nr.employed,
    # cons.price.idx sind hoch (zwischen 0.69 und 0.97).
    # Ökonomisch plausibel, da diese Variablen alle eng mit der wirtschaftlichen Lage und den Kreditbedingungen zusammenhängen, die wiederum die Wahrscheinlichkeit eines Festgeldkontos beeinflussen können.

    # Führt zu Multikollinearität, könnte in der Modellierung mit Hilfe von Log-Regressionen problematisch sein,
    # da es die Stabilität der Koeffizienten beeinträchtigen kann.

    # Entscheidung: Behalten nur eines der hoch korrelierten Features und entfernen die anderen in der Modellierung.
    # Wir behalten euribor3m, da er die höchste Variabilität und die höchste Korrelation mit y aufweist (0.29)
    # Wir entfernen daher in (4.1.) emp.var.rate, nr.employed, cons.price.idx.
    #features_to_remove = ['emp.var.rate', 'nr.employed', 'cons.price.idx']
    #features_to_remove = ['euribor3m', 'nr.employed']
    features_to_remove = ['emp.var.rate', 'nr.employed']

    # (3.2.2) Boxplot für jede numerische Variable
    # Ziel: Verständnis ob Ausprägungen einer Variable besonders stark mit y=1 assoziert sind
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = axes.flatten()

    for ax, col in zip(axes, num_features):
        sns.boxplot(
            data=data, x="y", y=col, ax=ax, #palette="Set2"
        )
        ax.set_title(f"{col} nach y")
        ax.set_xlabel("y")
        ax.set_ylabel(col)

    # leere Subplots ausblenden
    for i in range(len(num_features), len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    plt.savefig(
        f'{os.path.join(output_path, "Boxplot_Num")}.pdf',
        bbox_inches='tight'
    )  # Speichern der Grafik als PDF, bietet deutlich besser Qualität als PNG
    plt.show()
    plt.close()

    # (4) Feature Engineering: Erstellen/Entfernen von neuen Features oder Transformationen von Variablen

    # Entfernen

    # Entfernen der hoch korrelierten Features, um Multikollinearität zu vermeiden
    data = data.drop(columns=features_to_remove)

    # Entfernen von duration, da es laut den Datenbeschreibungen (bank-additional-names.txt) nicht vorhersagbar ist
    # Es wird erst nach Abschluss des Festgeldkontos bekannt und ist daher nicht sinnvoll in einem Prognosemodell verwendbar.
    data = data.drop(columns=['duration'])
    # Aktualisieren der Liste der numerischen Features, um die entfernten Features zu reflektieren
    num_features = [col for col in num_features if col not in features_to_remove and col != 'duration']

    # Erstellen von Dummy-Variablen für die kategorischen Variablen
    preprocessed = pd.get_dummies(data, columns=cat_features, drop_first=True, dtype=int)

    # (4.2) Aufteilen der Daten in Trainings- und Testset
    # Um die Bearbeitung der Aufgabe kurz zu halten, verzichte ich darauf die Hyperparameter des vorgeschlagene ML-Modells mit einem Validierungsset zu optimieren.
    # Stattdessen nutze ich das Testset ausschließlich zur finalen Evaluierung der Modelle, um eine realistische Einschätzung der Modellleistung zu erhalten.
    # Alternativ könnte man natürlich auch an der Stelle noch in einen Trainings- und Validierungsset aufteilen, um die Hyperparameter zu optimieren und Overfitting zu vermeiden. Die Option hab ich einkommentiert.
    # Allerdings ist es für komplexere Modelle wie Random Forests oder Gradient Boosting Machines notwendig, um Hyperparameter zu optimieren und Overfitting zu vermeiden.

    val_and_test_size = int(np.round(len(data) * 0.2))  # 20 % der Daten für Validierungs- und Testset
    x_train, x_test, y_train, y_test = train_test_split(
        preprocessed.drop(['y'], axis=1), preprocessed['y'], test_size=val_and_test_size, random_state=1337
    )
    # x_train, x_valid, y_train, y_valid = train_test_split(x_train, y_train, test_size=val_and_test_size)

    # (4.3) Transformation der Features mit Hilfe von Standardisierung
    # Um keinen Look-ahead Bias zu erzeugen, berechne ich die Standardisierung nur auf dem Trainingsset und wende sie dann auf das Testset an.
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train[num_features])
    x_test_scaled = scaler.transform(x_test[num_features])

    means, stds = x_train[num_features].mean(), x_train[num_features].std()

    x_train[num_features] = (x_train[num_features] - means) / stds
    x_test[num_features] = (x_test[num_features] - means) / stds

    # (5) Modellierung:
    # Ziel: Prognosemodelle erstellen, um die Zielvariable y vorherzusagen.
    # Ich nutze ein logistisches Regressionsmodell und einen Random Forest. Alternativ könnte man natürlich auch noch
    # komplexere Modelle wie Gradient Boosting Machines oder neuronale Netze nutzen.

    # Zielmetrik: Da die Zielvariable stark unausgeglichen ist, ist die Genauigkeit (accuracy) nicht besonders aussagekräftig.
    # Ein Modell, das immer y=0 vorhersagt, würde eine Genauigkeit von ca. 89% erreichen.
    # Das ist aus ökonomischer Sicht jedoch kein wertvolles Modell, da wir als Bank Fälle identifizieren möchten,
    # in denen der Kunde das Festgeldkonto abschließt (y=1). Das heißt unser Modell soll uns helfen, Kunden zu
    # identifizieren, die das Konto abschließen, damit wir gezielt Marketingmaßnahmen ergreifen können, um diese Kunden zu gewinnen.

    # Die Frage daher ist: Wie teuer ist es, einen Kunden der das Konto nicht abgeschlossen hat fälschlicherweise als
    # einen Kunden zu identifizieren, der das Konto abgeschlossen hat (falsch positiv), im Vergleich zu,
    # einen Kunden der das Konto abgeschlossen hat/hätte nicht als potenziellen Adressaten zu identifizieren (falsch negativ)?
    #
    # Da es sich hier um eine telefonische Werbekampagne haltet, gehe ich davon aus, dass die Kosten für einen
    # falsch positiven Fall (z.B. Kosten für den Anruf, mögliche Verärgerung des Kunden) relativ gering sind im
    # Vergleich zu den Opportunitätskosten eines falsch negativen Falls (verpasste Chance einen Kunden zu gewinnen,
    # der das Konto abschließt und damit verpasster Ertrag).
    # Daher schlage ich als Zielmetrik den Recall vor, da es wichtiger ist, alle positiven Fälle (y=1) zu identifizieren,
    # auch wenn dies auf Kosten einiger falsch positiver Fälle geht.

    # Einschränkend sei aber gesagt, dass ein hoher Recall alleine keine allumfassende Metrik darstellt. Ein Modell
    # das alle Fälle als positiv (y=1) klassifiziert, würde zwar einen perfekten Recall von 1 erreichen,
    # aber es würde auch eine große Anzahl von falsch positiven Fällen generieren, was zu ineffizienten
    # Marketingmaßnahmen führen könnte. Daher ist es wichtig, neben dem Recall auch die Präzision im Auge zu behalten,
    # um ein ausgewogenes Verständnis der Modellleistung zu erhalten. Alternativ kann man natürlich auch
    # den F1 Score betrachten (oder ROC-AUC) der das harmonische Mittel zwischen Präzision und Recall darstellt.


    # (5.1) Logistische Regression
    # Bevorzuge hier tatsächlich statsmodels, da es eine ausführliche Zusammenfassung der Ergebnisse bietet,
    # und einem bei Fehlspezifikationen viel mehr Hinweise liefert.

    # Vor Schätzung müssen wir noch die Imbalance der Zielvariable adressieren, da die logistische Regression
    # sonst dazu neigt, die Mehrheitsklasse (y=0) zu bevorzugen und dadurch einen sehr schlechten Recall für die
    # Minderheitsklasse (y=1) zu erzielen.
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    weights = np.where(y_train == 1, pos_weight, 1)

    logit_model = sm.Logit(y_train, sm.add_constant(x_train))
    result = logit_model.fit(method='bfgs', weights=weights)
    print(result.summary())

    # An dieser Stelle können wir die Plausibilität der Koeffizienten prüfen, um die Validität des Modells zu prüfen
    # Bspw: Koeffizient für consumer confidence index erwarten wir positiv, da ein höheres Verbrauchervertrauen darauf
    # hindeutet, dass die Kunden eher bereit sind, Geld zu investieren und damit die Wahrscheinlichkeit eines
    # Festgeldkontos erhöhen könnte.
    # Das ist auch der Fall, was ein Indiz für die Validität des Modells ist.

    y_proba = result.predict(sm.add_constant(x_test))
    y_pred_log_reg = (y_proba >= 0.5).astype(int)

    print(classification_report(y_test, y_pred_log_reg, digits=4))
    # PRC und AP für Log Regression
    precision_log, recall_log, threshold = precision_recall_curve(y_test, y_proba)
    ap_log = average_precision_score(y_test, y_proba)

    # (5.2) Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=100,  # Default ist 100, ist ein Hyperparameter des Modells den man mit Hilfe eins Val-Sets noch optimieren könnte
        max_depth=10,  # weiterer Hyperparameter der die max. Länge eines Baums im Forest definiert
        random_state=1337,
        class_weight='balanced' # adressieren der Imbalance der Zielvariable mit class_weight='balanced'
    )
    rf_model.fit(x_train, y_train)
    y_proba_rf = rf_model.predict_proba(x_test)[:, 1]  # Wahrscheinlichkeiten für die positive Klasse (y=1), für ROC
    y_pred_rf = rf_model.predict(x_test)
    print(classification_report(y_test, y_pred_rf, digits=4))

    # PRC und AP für Random Forest
    precision_rf, recall_rf, _ = precision_recall_curve(y_test, y_proba_rf)
    ap_rf = average_precision_score(y_test, y_proba_rf)

    # PRC Kurven für beide Modelle im Vergleich
    plt.figure(figsize=(8, 6))

    # Plots für beide Modelle
    plt.plot(recall_log, precision_log, label=f"Logit (AP = {ap_log:.3f})")
    plt.plot(recall_rf, precision_rf, label=f"Random Forest (AP = {ap_rf:.3f})")

    # Baseline (Anteil der positiven Klasse am Testset)
    baseline = y_test.sum() / len(y_test)
    plt.axhline(y=baseline, color='grey', linestyle='--', label=f'Baseline ((AP: {baseline:.3f})')

    # Achsenbeschriftung & Styling
    plt.xlabel("Recall (True Positive Rate)")
    plt.ylabel("Precision (Positive Predictive Value)")
    plt.title("Precision-Recall Curve Comparison")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)

    plt.tight_layout()

    # Speichern als PDF
    plt.savefig(
        f'{os.path.join(output_path, "PRC_Comparison")}.pdf',
        bbox_inches='tight'
    )

    plt.show()
    plt.close()