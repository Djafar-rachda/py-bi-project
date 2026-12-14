"""Lightweight English / French internationalisation for the UI.

Design
------
The application is written in English. Instead of replacing every literal with
an opaque key, :func:`t` accepts the English text itself and looks it up in a
French dictionary. Any string that has not been translated yet simply falls
back to English, so a missing entry can never break a page or leak a key name.

The selected language lives in ``st.session_state['ui_language']``. When the
module is used outside a Streamlit session (unit tests, pure helpers) English is
used automatically.
"""

from __future__ import annotations

from typing import Any

try:  # Streamlit is always installed in the app, but keep imports defensive.
    import streamlit as st
except Exception:  # pragma: no cover - only for exotic import environments
    st = None  # type: ignore[assignment]


LANGUAGE_KEY = "ui_language"
LANGUAGE_OPTIONS: tuple[str, ...] = ("English", "Français")
DEFAULT_LANGUAGE = "English"


def current_language() -> str:
    """Return the active language name, defaulting to English."""

    if st is None:
        return DEFAULT_LANGUAGE
    try:
        value = st.session_state.get(LANGUAGE_KEY, DEFAULT_LANGUAGE)
    except Exception:  # pragma: no cover - no active session
        return DEFAULT_LANGUAGE
    return value if value in LANGUAGE_OPTIONS else DEFAULT_LANGUAGE


def is_french() -> bool:
    """True when the French interface is selected."""

    return current_language() == "Français"


# English -> French. Keep entries short and UI-oriented. Formatting
# placeholders (``{name}``) are preserved by ``str.format`` in :func:`tf`.
FRENCH: dict[str, str] = {
    # Shell
    "Navigation": "Navigation",
    "Theme": "Thème",
    "Language": "Langue",
    "Workspace": "Espace de travail",
    "Appearance of the whole workspace.": "Apparence de l'espace de travail.",
    "Interface language.": "Langue de l'interface.",
    "Business Intelligence workspace": "Espace de Business Intelligence",
    # Welcome / landing
    "Welcome": "Bienvenue",
    "Welcome to PyBI Studio": "Bienvenue dans PyBI Studio",
    "Analytics workspace": "Espace d'analyse",
    "A calm, end-to-end workspace for turning raw data into trusted analysis. Import, clean, explore, visualise, measure, report and model — without leaving the same environment.": (
        "Un espace de travail clair et complet pour transformer des données brutes en analyses fiables. Importez, nettoyez, explorez, visualisez, mesurez, rédigez et modélisez sans quitter le même environnement."
    ),
    "Seven connected workspaces": "Sept espaces connectés",
    "One dataset, one session": "Un jeu de données, une session",
    "English & French": "Anglais et français",
    "Start My Project": "Démarrer mon projet",
    "Enter the workspace. Your current dataset and session are kept.": (
        "Entrez dans l'espace de travail. Votre jeu de données et votre session sont conservés."
    ),
    "Your session dataset “{name}” ({rows:,} rows) will be kept. Start My Project opens Data Visualization so you can continue building.": (
        "Votre jeu de données « {name} » ({rows:,} lignes) sera conservé. Démarrer mon projet ouvre la Visualisation des données pour poursuivre la construction."
    ),
    "No dataset is loaded yet, so Start My Project opens Data Import & Profiling. You can also choose any workspace from the navigation rail.": (
        "Aucun jeu de données n'est encore chargé : Démarrer mon projet ouvre l'Importation et profilage des données. Vous pouvez aussi choisir un espace dans la navigation."
    ),
    "Import": "Importer",
    "Clean": "Nettoyer",
    "Explore": "Explorer",
    "Visualise": "Visualiser",
    "Measure": "Mesurer",
    "Report": "Rapport",
    "Model": "Modéliser",
    "What you can do": "Ce que vous pouvez faire",
    "Seven workspaces, one analytical thread": "Sept espaces, un même fil analytique",
    "Each workspace has a distinct job. Move between them freely; the session keeps your place.": (
        "Chaque espace a un rôle distinct. Circulez librement : la session conserve votre contexte."
    ),
    "Bring in CSV or Excel files, detect column types, and review quality, completeness and distribution.": (
        "Importez des fichiers CSV ou Excel, détectez les types de colonnes et examinez la qualité, la complétude et la distribution."
    ),
    "Build per-column cleaning plans, preview every change, and keep a reversible history of the working copy.": (
        "Construisez des plans de nettoyage par colonne, prévisualisez chaque changement et conservez un historique réversible de la copie de travail."
    ),
    "Search, filter, sort and summarise the original or cleaned dataset, then export exactly what you see.": (
        "Recherchez, filtrez, triez et résumez le jeu de données d'origine ou nettoyé, puis exportez exactement ce que vous voyez."
    ),
    "Compose as many independent charts as you need, each with its own axes, filters, aggregation and styling.": (
        "Composez autant de graphiques indépendants que nécessaire, chacun avec ses axes, filtres, agrégation et style."
    ),
    "Arrange selected charts and analytical indicators into a focused performance canvas with shared filters.": (
        "Organisez les graphiques et indicateurs sélectionnés dans un tableau de performance clair avec des filtres partagés."
    ),
    "Assemble dataset facts, quality notes, statistics, charts and written commentary into an exportable report.": (
        "Rassemblez les faits du jeu de données, notes de qualité, statistiques, graphiques et commentaires dans un rapport exportable."
    ),
    "Train and compare supervised models with leakage-safe preprocessing, clear metrics and saved predictions.": (
        "Entraînez et comparez des modèles supervisés avec un prétraitement sans fuite, des métriques claires et des prédictions enregistrées."
    ),
    # Page names
    "Data Import & Profiling": "Importation et profilage des données",
    "Data Cleaning & Transformation": "Nettoyage et transformation des données",
    "Data Explorer": "Explorateur de données",
    "Data Visualization": "Visualisation des données",
    "Dashboard & KPIs": "Tableau de bord et KPI",
    "Report Builder": "Générateur de rapports",
    "Machine Learning Studio": "Studio de Machine Learning",
    # Shared vocabulary
    "Dataset": "Jeu de données",
    "Columns": "Colonnes",
    "Column": "Colonne",
    "Rows": "Lignes",
    "Row": "Ligne",
    "Missing": "Manquant",
    "Missing values": "Valeurs manquantes",
    "Duplicate rows": "Lignes dupliquées",
    "Type": "Type",
    "Title": "Titre",
    "Description": "Description",
    "Name": "Nom",
    "Value": "Valeur",
    "Values": "Valeurs",
    "Count": "Nombre",
    "Sum": "Somme",
    "Mean": "Moyenne",
    "Median": "Médiane",
    "Minimum": "Minimum",
    "Maximum": "Maximum",
    "Distinct count": "Nombre de valeurs distinctes",
    "None": "Aucun",
    "Other": "Autre",
    "Apply": "Appliquer",
    "Reset": "Réinitialiser",
    "Clear": "Effacer",
    "Save": "Enregistrer",
    "Load": "Charger",
    "Delete": "Supprimer",
    "Export": "Exporter",
    "Download": "Télécharger",
    "Preview": "Aperçu",
    "Settings": "Paramètres",
    "Filters": "Filtres",
    "No dataset loaded.": "Aucun jeu de données chargé.",
    "Load a dataset in Data Import & Profiling first.": (
        "Chargez d'abord un jeu de données dans Importation et profilage des données."
    ),
    "Original dataset": "Jeu de données d'origine",
    "Working dataset": "Jeu de données de travail",
    "Working dataset (after cleaning)": "Jeu de données de travail (après nettoyage)",
    "Dataset source": "Source des données",
    "All rows": "Toutes les lignes",
    "rows": "lignes",
    "columns": "colonnes",
    "No rows match the current filters.": (
        "Aucune ligne ne correspond aux filtres actuels."
    ),
    "The dataset is empty.": "Le jeu de données est vide.",
    "This action is unavailable for the selected column.": (
        "Cette action n'est pas disponible pour la colonne sélectionnée."
    ),
    "Chart type": "Type de graphique",
    "X axis": "Axe X",
    "Y axis": "Axe Y",
    "Group / color": "Groupe / couleur",
    "Aggregation": "Agrégation",
    "Group by": "Regrouper par",
    "Missing values": "Valeurs manquantes",
    "Missing-value handling": "Gestion des valeurs manquantes",
    "Drop rows with missing values": "Supprimer les lignes avec valeurs manquantes",
    "Treat missing values as zero": "Traiter les valeurs manquantes comme zéro",
    "Show missing values as a category": "Afficher les valeurs manquantes comme catégorie",
    "Sort": "Trier",
    "Orientation": "Orientation",
    "Vertical": "Vertical",
    "Horizontal": "Horizontal",
    "Category": "Catégorie",
    "Number of bins": "Nombre de classes",
    "Maximum categories": "Nombre maximal de catégories",
    "Show legend": "Afficher la légende",
    "Show values": "Afficher les valeurs",
    "Logarithmic scale": "Échelle logarithmique",
    "Generate chart": "Générer le graphique",
    "Chart generated": "Graphique généré",
    "No valid values for this chart.": "Aucune valeur valide pour ce graphique.",
    "Select a numeric column for the Y axis.": (
        "Sélectionnez une colonne numérique pour l'axe Y."
    ),
    "Select a column for the X axis.": "Sélectionnez une colonne pour l'axe X.",
    "Select two or more numeric columns.": (
        "Sélectionnez au moins deux colonnes numériques."
    ),
    "Correlation heatmap": "Matrice de corrélation",
    "Bar chart": "Diagramme en barres",
    "Line chart": "Courbe",
    "Pie chart": "Diagramme circulaire",
    "Donut chart": "Diagramme en anneau",
    "Scatter plot": "Nuage de points",
    "Histogram": "Histogramme",
    "Box plot": "Boîte à moustaches",
    "Top values only": "Meilleures valeurs seulement",
    "Other categories are grouped.": "Les autres catégories sont regroupées.",
    "Highlighted": "Mis en évidence",
    # Dashboard
    "Dashboard": "Tableau de bord",
    "KPI": "KPI",
    "KPIs": "KPI",
    "Add KPI": "Ajouter un KPI",
    "Suggested KPIs": "KPI suggérés",
    "Standard deviation": "Écart type",
    "Replace with suggestions": "Remplacer par les suggestions",
    "Adds missing suggested KPIs without removing your existing cards.": (
        "Ajoute les KPI suggérés manquants sans supprimer vos cartes existantes."
    ),
    "KPI title": "Titre du KPI",
    "KPI column": "Colonne du KPI",
    "KPI function": "Fonction du KPI",
    "Format": "Format",
    "Decimals": "Décimales",
    "Prefix": "Préfixe",
    "Suffix": "Suffixe",
    "Number": "Nombre",
    "Decimal": "Décimal",
    "Percent": "Pourcentage",
    "Currency": "Devise",
    "No KPIs configured.": "Aucun KPI configuré.",
    "Dashboard title": "Titre du tableau de bord",
    "Layout columns": "Colonnes de mise en page",
    "Add visual": "Ajouter un visuel",
    "Visuals": "Visuels",
    "Suggest KPIs": "Suggérer des KPI",
    "Save dashboard": "Enregistrer le tableau de bord",
    "Load dashboard": "Charger un tableau de bord",
    "Export dashboard (HTML)": "Exporter le tableau de bord (HTML)",
    "Date analysis": "Analyse temporelle",
    "Date column": "Colonne de date",
    "Period": "Période",
    "Month": "Mois",
    "Week": "Semaine",
    "Day": "Jour",
    "Year": "Année",
    "Count over time": "Évolution du nombre",
    "Sum over time": "Évolution de la somme",
    "No date column available.": "Aucune colonne de date disponible.",
    "Filtered rows": "Lignes filtrées",
    "Active filters": "Filtres actifs",
    "Dashboard saved.": "Tableau de bord enregistré.",
    "Dashboard loaded.": "Tableau de bord chargé.",
    "Invalid dashboard file.": "Fichier de tableau de bord invalide.",
    "Configure at least one KPI or visual.": (
        "Configurez au moins un KPI ou un visuel."
    ),
    # Report
    "Report": "Rapport",
    "Report builder": "Générateur de rapports",
    "Report title": "Titre du rapport",
    "Subtitle": "Sous-titre",
    "Author": "Auteur",
    "Template": "Modèle",
    "Sections": "Sections",
    "Add section": "Ajouter une section",
    "Move section up": "Monter la section",
    "Move section down": "Descendre la section",
    "Section title": "Titre de la section",
    "Custom text": "Texte personnalisé",
    "Dataset overview": "Vue d'ensemble du jeu de données",
    "Data quality": "Qualité des données",
    "Cleaning summary": "Résumé du nettoyage",
    "Descriptive statistics": "Statistiques descriptives",
    "Visualizations": "Visualisations",
    "Generate report": "Générer le rapport",
    "Report generated": "Rapport généré",
    "Download HTML": "Télécharger le HTML",
    "Download PDF": "Télécharger le PDF",
    "Save report": "Enregistrer le rapport",
    "Load report": "Charger un rapport",
    "No sections selected.": "Aucune section sélectionnée.",
    "Report preview": "Aperçu du rapport",
    "Full report": "Rapport complet",
    "Executive summary": "Résumé exécutif",
    "Data quality report": "Rapport de qualité des données",
    "Blank report": "Rapport vierge",
    "Add at least one section.": "Ajoutez au moins une section.",
    "Report saved.": "Rapport enregistré.",
    "Report loaded.": "Rapport chargé.",
    "Invalid report file.": "Fichier de rapport invalide.",
    # ML
    "Machine Learning": "Machine Learning",
    "Task": "Tâche",
    "Classification": "Classification",
    "Regression": "Régression",
    "Target column": "Colonne cible",
    "Feature columns": "Colonnes de variables",
    "Model": "Modèle",
    "Models": "Modèles",
    "Test size": "Taille du test",
    "Random state": "Graine aléatoire",
    "Split strategy": "Stratégie de découpage",
    "Random split": "Découpage aléatoire",
    "Stratified split": "Découpage stratifié",
    "Chronological split": "Découpage chronologique",
    "Cross-validation folds": "Nombre de plis de validation croisée",
    "Tune hyperparameters": "Optimiser les hyperparamètres",
    "Train model": "Entraîner le modèle",
    "Automatic ML experiment": "Expérience ML automatique",
    "Run automatic experiment": "Lancer l’expérience automatique",
    "Suggested target": "Cible suggérée",
    "Suggested task": "Tâche suggérée",
    "Automatic experiment results": "Résultats de l’expérience automatique",
    "Best model": "Meilleur modèle",
    "Why this model": "Pourquoi ce modèle",
    "Models to compare: ": "Modèles à comparer : ",
    "I confirm this target and task for the automatic experiment.": "Je confirme cette cible et cette tâche pour l’expérience automatique.",
    "Training and comparing models…": "Entraînement et comparaison des modèles…",
    "No model trained successfully. Check the comparison table for errors.": "Aucun modèle n’a été entraîné avec succès. Consultez le tableau de comparaison pour les erreurs.",
    "Regression and classification metrics are compared only within the same task.": "Les métriques de régression et de classification ne sont comparées qu’au sein du même type de tâche.",
    "Uses the selected target and task, trains all compatible models on the same split, and compares them with task-appropriate metrics. Nothing runs until you confirm.": "Utilise la cible et la tâche sélectionnées, entraîne tous les modèles compatibles sur la même séparation et les compare avec des métriques adaptées. Rien ne s’exécute tant que vous ne confirmez pas.",
    "Select at least one recommended chart.": "Sélectionnez au moins un graphique recommandé.",
    "Suggestions are based on detected column types. Select the ones you want to add; nothing is added automatically.": "Les suggestions sont basées sur les types détectés. Sélectionnez celles à ajouter ; rien n’est ajouté automatiquement.",
    "These charts have already been added to your workspace. You can edit them directly or change your selection to add new charts.": "Ces graphiques ont déjà été ajoutés à votre espace de travail. Vous pouvez les modifier directement ou changer votre sélection pour en ajouter de nouveaux.",
    "Training results": "Résultats de l'entraînement",
    "Comparison": "Comparaison",
    "Feature importance": "Importance des variables",
    "Experiment history": "Historique des expériences",
    "Predictions": "Prédictions",
    "Predict on new data": "Prédire sur de nouvelles données",
    "Download predictions (CSV)": "Télécharger les prédictions (CSV)",
    "Save model": "Enregistrer le modèle",
    "Load model": "Charger un modèle",
    "Clear history": "Effacer l'historique",
    "Accuracy": "Exactitude",
    "Precision": "Précision",
    "Recall": "Rappel",
    "F1 score": "Score F1",
    "ROC AUC": "AUC ROC",
    "Confusion matrix": "Matrice de confusion",
    "Classification report": "Rapport de classification",
    "Actual vs predicted": "Réel vs prédit",
    "Residuals": "Résidus",
    "Cross-validation": "Validation croisée",
    "Best parameters": "Meilleurs paramètres",
    "No trained model yet.": "Aucun modèle entraîné.",
    "Select a target column.": "Sélectionnez une colonne cible.",
    "Select at least one feature column.": (
        "Sélectionnez au moins une colonne de variable."
    ),
    "The target column cannot also be a feature.": (
        "La colonne cible ne peut pas être aussi une variable."
    ),
    "The dataset is too small to train and test a model.": (
        "Le jeu de données est trop petit pour entraîner et tester un modèle."
    ),
    "Target has too few distinct values for classification.": (
        "La cible a trop peu de valeurs distinctes pour la classification."
    ),
    "Regression requires a numeric target.": (
        "La régression nécessite une cible numérique."
    ),
    "Possible identifier columns were excluded from the features by default.": (
        "Les colonnes ressemblant à des identifiants ont été exclues par défaut."
    ),
    "Model trained successfully.": "Modèle entraîné avec succès.",
    "Model saved.": "Modèle enregistré.",
    "Model loaded.": "Modèle chargé.",
    "Invalid model file.": "Fichier de modèle invalide.",
    "Train at least one model first.": "Entraînez d'abord un modèle.",
    "Required prediction columns are missing.": (
        "Des colonnes requises pour la prédiction sont manquantes."
    ),
    "Leakage-safe preprocessing": "Prétraitement sans fuite de données",
    "Preprocessing is fitted on the training split only.": (
        "Le prétraitement est ajusté uniquement sur l'échantillon d'entraînement."
    ),
    # P5 visualization additions
    "Build generic, themed charts from the current dataset.": (
        "Créez des graphiques génériques et thémés à partir du jeu de données actuel."
    ),
    "Chart builder": "Générateur de graphiques",
    "Charts are built from a read-only view; the dataset is never modified.": (
        "Les graphiques sont construits à partir d'une vue en lecture seule ; le jeu de données n'est jamais modifié."
    ),
    "The chart updates when you change any option.": (
        "Le graphique se met à jour lorsque vous modifiez une option."
    ),
    "No compatible columns are available.": "Aucune colonne compatible n'est disponible.",
    "Category, date or numeric axis.": "Axe catégoriel, temporel ou numérique.",
    "Marker size": "Taille des marqueurs",
    "How rows in each group are combined.": (
        "Comment les lignes de chaque groupe sont combinées."
    ),
    "No aggregation: every filtered row is plotted.": (
        "Aucune agrégation : chaque ligne filtrée est représentée."
    ),
    "Display options": "Options d'affichage",
    "{rows:,} rows used": "{rows:,} lignes utilisées",
    "Download chart (HTML)": "Télécharger le graphique (HTML)",
    "No columns have a type suitable for these filters.": (
        "Aucune colonne n'a un type adapté à ces filtres."
    ),
    "Values for {column}": "Valeurs pour {column}",
    "{column} date range": "Plage de dates de {column}",
    "Numeric columns": "Colonnes numériques",
    "Chart title": "Titre du graphique",
    "Visualization": "Visualisation",
    "Recommended charts": "Graphiques recommandés",
    "Add selected charts": "Ajouter les graphiques sélectionnés",
    "Why this chart": "Pourquoi ce graphique",
    "No chart recommendation available for this dataset.": "Aucune recommandation de graphique disponible pour ce jeu de données.",
    "{rows:,} rows × {columns:,} columns": "{rows:,} lignes × {columns:,} colonnes",
    "Rows in the current source": "Lignes dans la source actuelle",
    "Columns in the current source": "Colonnes dans la source actuelle",
    "Measures available for chart axes": "Mesures disponibles pour les axes",
    "Missing cells in the source": "Cellules manquantes dans la source",
    "Filters applied": "Filtres appliqués",
    "Empty selection means no filter.": "Une sélection vide signifie aucun filtre.",
    "{count} values match; showing {shown}. Use the column search in Data Explorer for very high cardinality.": (
        "{count} valeurs correspondent ; {shown} affichées. Utilisez la recherche de colonne dans l'Explorateur de données pour les très forte cardinalités."
    ),
    "{column} minimum": "Minimum de {column}",
    "{column} maximum": "Maximum de {column}",
    "Zero or negative means all categories, capped at 200.": (
        "Zéro ou négatif signifie toutes les catégories, plafonnées à 200."
    ),
    "Numeric measure. Leave empty for Count.": (
        "Mesure numérique. Laissez vide pour le nombre de lignes."
    ),
    # P6 dashboard additions
    "One canvas for KPI cards, visuals, filters and date analysis.": (
        "Un espace unique pour les cartes KPI, visuels, filtres et analyses temporelles."
    ),
    "KPI configuration": "Configuration des KPI",
    "Add, remove and format KPI cards.": "Ajoutez, supprimez et formatez les cartes KPI.",
    "Charts share the dashboard filters.": (
        "Les graphiques partagent les filtres du tableau de bord."
    ),
    "KPIs and visuals use the same filtered rows.": (
        "Les KPI et les visuels utilisent les mêmes lignes filtrées."
    ),
    "Add suggested KPIs": "Ajouter les KPI suggérés",
    "No visuals configured.": "Aucun visuel configuré.",
    "Save, load and export": "Enregistrer, charger et exporter",
    "Dashboard settings": "Paramètres du tableau de bord",
    "Replaces the current KPI list with the suggestions.": (
        "Remplace la liste actuelle des KPI par les suggestions."
    ),
    "Load a dashboard configuration saved by PyBI Studio.": (
        "Chargez une configuration de tableau de bord enregistrée par PyBI Studio."
    ),
    "Rows after dashboard filters": "Lignes après les filtres du tableau de bord",
    "Configured KPI cards": "Cartes KPI configurées",
    "Configured charts": "Graphiques configurés",
    "{count} values match; showing {shown}.": (
        "{count} valeurs correspondent ; {shown} affichées."
    ),
    "Remove": "Supprimer",
    "Remove this KPI from the dashboard.": (
        "Supprimer ce KPI du tableau de bord."
    ),
    "Visual": "Visuel",
    # P7 report additions
    "{count} section(s). Disabled sections are skipped.": (
        "{count} section(s). Les sections désactivées sont ignorées."
    ),
    "Assemble dataset facts, quality notes, statistics, charts and custom text.": (
        "Assemblez les informations du jeu de données, notes de qualité, statistiques, graphiques et texte personnalisé."
    ),
    "Include in report": "Inclure dans le rapport",
    "Save and load": "Enregistrer et charger",
    "Apply template": "Appliquer le modèle",
    "{active} of {total} sections will be included.": (
        "{active} sections sur {total} seront incluses."
    ),
    "{sections} section(s) · {charts} chart(s) · HTML + PDF": (
        "{sections} section(s) · {charts} graphique(s) · HTML + PDF"
    ),
    "Choose a template or edit sections, then generate the report to preview and export it.": (
        "Choisissez un modèle ou modifiez les sections, puis générez le rapport pour le prévisualiser et l'exporter."
    ),
    "No numeric columns are available for the Y axis.": (
        "Aucune colonne numérique n'est disponible pour l'axe Y."
    ),
    "Remove section": "Supprimer la section",
    "Applying a template replaces the current section list.": (
        "Appliquer un modèle remplace la liste actuelle des sections."
    ),
    "Replaces the current sections with the selected template.": (
        "Remplace les sections actuelles par le modèle sélectionné."
    ),
    "The configuration changed since this report was generated. Generate it again to update the preview.": (
        "La configuration a changé depuis la génération de ce rapport. Générez-le à nouveau pour mettre à jour l'aperçu."
    ),
    "Write the narrative for this section.": (
        "Rédigez le texte narratif de cette section."
    ),
    "This section is generated automatically from the current data.": (
        "Cette section est générée automatiquement à partir des données actuelles."
    ),
    "Download report (HTML)": "Télécharger le rapport (HTML)",
    "Download report (PDF)": "Télécharger le rapport (PDF)",
    "Charts": "Graphiques",
    "HTML size": "Taille HTML",
    "PDF size": "Taille PDF",
    # P8 ML additions
    "{rows:,} rows · {features} features · {numeric} numeric columns · target {target}": (
        "{rows:,} lignes · {features} variables · {numeric} colonnes numériques · cible {target}"
    ),
    "Train, compare and save supervised models with leakage-safe preprocessing.": (
        "Entraînez, comparez et enregistrez des modèles supervisés avec un prétraitement sans fuite."
    ),
    "Training setup": "Configuration de l'entraînement",
    "Preprocessing is fitted on the training split only; data cleaning remains a separate earlier step.": (
        "Le prétraitement est ajusté uniquement sur l'échantillon d'entraînement ; le nettoyage des données reste une étape antérieure distincte."
    ),
    "Training failed": "Échec de l'entraînement",
    "{model} · {strategy} · {train:,} training rows · {test:,} test rows · {features} features": (
        "{model} · {strategy} · {train:,} lignes d'entraînement · {test:,} lignes de test · {features} variables"
    ),
    "Largest absolute coefficients or tree importances.": (
        "Plus grands coefficients absolus ou importances des arbres."
    ),
    "Compare models": "Comparer les modèles",
    "Save and load models": "Enregistrer et charger des modèles",
    "Run predictions": "Lancer les prédictions",
    "Metrics describe the untouched test split.": (
        "Les métriques décrivent l'échantillon de test intact."
    ),
    "Only supervised models compatible with the selected task are listed.": (
        "Seuls les modèles supervisés compatibles avec la tâche sélectionnée sont proposés."
    ),
    "Every selected column is available to the model.": (
        "Chaque colonne sélectionnée est disponible pour le modèle."
    ),
    "Grid search runs on the training split only.": (
        "La recherche sur grille s'exécute uniquement sur l'échantillon d'entraînement."
    ),
    "mean {mean:.3f} ± {std:.3f} over {folds} folds": (
        "moyenne {mean:.3f} ± {std:.3f} sur {folds} plis"
    ),
    "Only one model is available for this task, so comparison is not needed.": (
        "Un seul modèle est disponible pour cette tâche ; la comparaison n'est pas nécessaire."
    ),
    "No experiments have been recorded yet.": (
        "Aucune expérience n'a encore été enregistrée."
    ),
    "Ready to predict · {model} · target {target} · saved {saved}": (
        "Prêt pour la prédiction · {model} · cible {target} · enregistré {saved}"
    ),
    "Train or load a model first.": "Entraînez ou chargez d'abord un modèle.",
    "Prediction data (CSV)": "Données de prédiction (CSV)",
    "Training model…": "Entraînement du modèle…",
    "The configuration changed since this model was trained. Train again to refresh the results.": (
        "La configuration a changé depuis l'entraînement de ce modèle. Réentraînez-le pour actualiser les résultats."
    ),
    "Drop likely identifiers from features": (
        "Exclure les identifiants probables des variables"
    ),
    "No date column is available. Chronological splitting needs one; switch to a random split or add a date column.": (
        "Aucune colonne de date n'est disponible. Le découpage chronologique en a besoin ; passez à un découpage aléatoire ou ajoutez une colonne de date."
    ),
    "ROC-AUC: {value:.3f}": "AUC ROC : {value:.3f}",
    "ROC-AUC is unavailable for this target or test split.": (
        "L'AUC ROC n'est pas disponible pour cette cible ou cet échantillon de test."
    ),
    "Training and comparing models…": "Entraînement et comparaison des modèles…",
    "Choose a model file first.": "Choisissez d'abord un fichier de modèle.",
    "{rows:,} rows scored with {model}.": "{rows:,} lignes évaluées avec {model}.",
    "Identifiers are usually row keys rather than predictive signals. Uncheck to include them deliberately.": (
        "Les identifiants sont généralement des clés de ligne plutôt que des signaux prédictifs. Décochez pour les inclure volontairement."
    ),
    "Rows are sorted by this column before the chronological split.": (
        "Les lignes sont triées par cette colonne avant le découpage chronologique."
    ),
    "{model}: {metric} = {value:.3f}": "{model} : {metric} = {value:.3f}",
    "Model loaded: {model} (target {target}).": (
        "Modèle chargé : {model} (cible {target})."
    ),
    "Scoring rows…": "Évaluation des lignes…",
    "The CSV could not be read: {error}": "Le CSV n'a pas pu être lu : {error}",
    # P5 multi-chart workspace and SQLite projects
    "Create and manage multiple independent charts in one project.": (
        "Créez et gérez plusieurs graphiques indépendants dans un même projet."
    ),
    "Project workspace": "Espace de projet",
    "Charts are saved to the local SQLite project store.": (
        "Les graphiques sont enregistrés dans le stockage de projets SQLite local."
    ),
    "{charts:,} chart(s) · SQLite persistence · {saved}": (
        "{charts:,} graphique(s) · persistance SQLite · {saved}"
    ),
    "saved {date}": "enregistré le {date}",
    "not saved yet": "pas encore enregistré",
    "Unsaved changes": "Modifications non enregistrées",
    "Saved project": "Projet enregistré",
    "Project name": "Nom du projet",
    "The name shown when reopening this project.": (
        "Le nom affiché lors de la réouverture de ce projet."
    ),
    "Saved projects": "Projets enregistrés",
    "Opening a project replaces the current chart workspace.": (
        "Ouvrir un projet remplace l'espace de graphiques actuel."
    ),
    "No saved projects yet. Save the current workspace to create one.": (
        "Aucun projet enregistré. Enregistrez l'espace actuel pour en créer un."
    ),
    "New project": "Nouveau projet",
    "Start a fresh workspace with one chart.": (
        "Démarrer un nouvel espace avec un graphique."
    ),
    "Open project": "Ouvrir le projet",
    "Save project": "Enregistrer le projet",
    "Persist the current project and every chart configuration to SQLite.": (
        "Enregistrer le projet actuel et toutes les configurations de graphiques dans SQLite."
    ),
    "Delete project": "Supprimer le projet",
    "Opening another project replaces the current workspace. Save first if you want to keep these edits.": (
        "Ouvrir un autre projet remplace l'espace actuel. Enregistrez d'abord si vous souhaitez conserver ces modifications."
    ),
    "This project was saved with {saved}, but the current dataset is {current}. Charts that reference missing columns will show a validation error.": (
        "Ce projet a été enregistré avec {saved}, mais le jeu de données actuel est {current}. Les graphiques qui référencent des colonnes manquantes afficheront une erreur de validation."
    ),
    "Project saved: {name}.": "Projet enregistré : {name}.",
    "The project could not be saved: {error}": (
        "Le projet n'a pas pu être enregistré : {error}"
    ),
    "Select a saved project first.": "Sélectionnez d'abord un projet enregistré.",
    "The project could not be opened: {error}": (
        "Le projet n'a pas pu être ouvert : {error}"
    ),
    "The selected project no longer exists.": "Le projet sélectionné n'existe plus.",
    "Project opened. It was saved with {saved}; the current dataset is {current}. Charts whose columns no longer exist will show a clear error.": (
        "Projet ouvert. Il a été enregistré avec {saved} ; le jeu de données actuel est {current}. Les graphiques dont les colonnes n'existent plus afficheront une erreur claire."
    ),
    "Project opened with {count:,} chart(s).": (
        "Projet ouvert avec {count:,} graphique(s)."
    ),
    "New project started with one chart. Configure charts, then save the project.": (
        "Nouveau projet démarré avec un graphique. Configurez les graphiques, puis enregistrez le projet."
    ),
    "There is no saved project to delete.": (
        "Aucun projet enregistré à supprimer."
    ),
    "The project could not be deleted: {error}": (
        "Le projet n'a pas pu être supprimé : {error}"
    ),
    "Project deleted. The charts remain open as an unsaved workspace.": (
        "Projet supprimé. Les graphiques restent ouverts comme espace non enregistré."
    ),
    "The chart no longer exists.": "Le graphique n'existe plus.",
    "The chart could not be created: {error}": (
        "Le graphique n'a pas pu être créé : {error}"
    ),
    "Included in dashboard": "Inclus dans le tableau de bord",
    "Preview is not available.": "L'aperçu n'est pas disponible.",
    "Edit": "Modifier",
    "Edit only this chart.": "Modifier uniquement ce graphique.",
    "Duplicate": "Dupliquer",
    "Create an independent copy of this chart.": (
        "Créer une copie indépendante de ce graphique."
    ),
    "Move up": "Monter",
    "Move down": "Descendre",
    "Delete only this chart.": "Supprimer uniquement ce graphique.",
    "Include in dashboard": "Inclure dans le tableau de bord",
    "Selected charts can be added to Dashboard & KPIs.": (
        "Les graphiques sélectionnés peuvent être ajoutés au Tableau de bord et KPI."
    ),
    "Edit chart: {name}": "Modifier le graphique : {name}",
    "Changes apply only to this chart. Other charts keep their own configuration.": (
        "Les modifications s'appliquent uniquement à ce graphique. Les autres conservent leur propre configuration."
    ),
    "Chart name": "Nom du graphique",
    "Apply changes": "Appliquer les modifications",
    "Cancel": "Annuler",
    "Chart updated. Save the project to persist it.": (
        "Graphique mis à jour. Enregistrez le projet pour le conserver."
    ),
    "Workspace layout": "Disposition de l'espace",
    "Number of chart cards per row on wide screens.": (
        "Nombre de cartes de graphiques par ligne sur les écrans larges."
    ),
    "Show previews": "Afficher les aperçus",
    "Disable previews to keep very large workspaces responsive.": (
        "Désactivez les aperçus pour garder les très grands espaces réactifs."
    ),
    "Export chart collection (HTML)": "Exporter la collection de graphiques (HTML)",
    "Download workspace (JSON)": "Télécharger l'espace de travail (JSON)",
    "{charts:,} chart(s) · {ready:,} ready for export": (
        "{charts:,} graphique(s) · {ready:,} prêt(s) pour l'export"
    ),
    "Charts in this workspace": "Graphiques dans cet espace",
    "Chart workspace": "Espace de graphiques",
    "Create as many charts as you need. Each chart keeps its own type, columns, filters, aggregation and styling.": (
        "Créez autant de graphiques que nécessaire. Chaque graphique conserve son propre type, ses colonnes, filtres, agrégation et style."
    ),
    "Add another independent chart to this project.": (
        "Ajouter un autre graphique indépendant à ce projet."
    ),
    "No charts yet. Use Create New Chart to start building the workspace.": (
        "Aucun graphique. Utilisez Créer un graphique pour commencer l'espace de travail."
    ),
    "{count:,} chart(s) in this project. Use Edit, Duplicate, Move or Delete on each card.": (
        "{count:,} graphique(s) dans ce projet. Utilisez Modifier, Dupliquer, Déplacer ou Supprimer sur chaque carte."
    ),
    "The chart being edited is shown above; all other charts are below.": (
        "Le graphique en cours de modification est affiché ci-dessus ; tous les autres sont ci-dessous."
    ),
    "All charts are currently represented by the editor above.": (
        "Tous les graphiques sont actuellement représentés par l'éditeur ci-dessus."
    ),
    "Create New Chart": "Créer un graphique",
    "Add charts from Visualization workspace": (
        "Ajouter des graphiques depuis l'espace de visualisation"
    ),
    "No charts are marked for dashboard inclusion. Open Data Visualization and tick 'Include in dashboard' on the charts you want.": (
        "Aucun graphique n'est marqué pour être inclus dans le tableau de bord. Ouvrez Visualisation des données et cochez « Inclure dans le tableau de bord » sur les graphiques souhaités."
    ),
    "Workspace charts": "Graphiques de l'espace",
    "Only charts marked for inclusion in the Visualization workspace are listed.": (
        "Seuls les graphiques marqués pour inclusion dans l'espace de visualisation sont listés."
    ),
    "Add selected charts": "Ajouter les graphiques sélectionnés",
    "Adds or refreshes dashboard visuals without changing the source charts.": (
        "Ajoute ou actualise les visuels du tableau de bord sans modifier les graphiques source."
    ),
    "Dashboard filters and layout stay independent from the Visualization workspace.": (
        "Les filtres et la mise en page du tableau de bord restent indépendants de l'espace de visualisation."
    ),
    "{added} chart(s) added, {updated} refreshed.": (
        "{added} graphique(s) ajouté(s), {updated} actualisé(s)."
    ),
    "Recommended action": "Action recommandée",
    "Nothing changes until you preview and apply the plan.": "Rien ne change tant que vous n’avez pas prévisualisé et appliqué le plan.",
    "A ready-to-read dashboard. KPIs are suggested automatically and charts come from Data Visualization.": (
        "Un tableau de bord prêt à lire. Les KPI sont suggérés automatiquement et les graphiques proviennent de Visualisation des données."
    ),
    "Filters (optional)": "Filtres (facultatifs)",
    "Filters are optional. Select columns only when you want to narrow the dashboard.": (
        "Les filtres sont facultatifs. Sélectionnez des colonnes seulement si vous voulez affiner le tableau de bord."
    ),
    "No filterable columns are available.": "Aucune colonne filtrable n’est disponible.",
    "Columns to filter": "Colonnes à filtrer",
    "Leave empty to show all rows. Only selected columns show filter controls.": (
        "Laissez vide pour afficher toutes les lignes. Seules les colonnes sélectionnées affichent des contrôles."
    ),
    "Customize dashboard (optional)": "Personnaliser le tableau de bord (facultatif)",
    "The dashboard works automatically. Use these options only if you want to customize it.": (
        "Le tableau de bord fonctionne automatiquement. Utilisez ces options seulement si vous souhaitez le personnaliser."
    ),
    "KPIs are suggested automatically. Add, remove or replace them if needed.": (
        "Les KPI sont suggérés automatiquement. Ajoutez-en, supprimez-en ou remplacez-les au besoin."
    ),
    "Date analysis (optional)": "Analyse temporelle (facultative)",
    "Add a time-based view when your data includes dates.": (
        "Ajoutez une vue temporelle lorsque vos données contiennent des dates."
    ),
    "Optional dashboard visuals": "Visuels facultatifs du tableau de bord",
    "Charts from Data Visualization are shown automatically. Add an extra dashboard visual only if genuinely needed.": (
        "Les graphiques de Visualisation des données sont affichés automatiquement. Ajoutez un visuel supplémentaire seulement si nécessaire."
    ),
    "Charts included from Data Visualization": "Graphiques inclus depuis Visualisation des données",
    "KPIs and charts use the same filtered rows.": "Les KPI et les graphiques utilisent les mêmes lignes filtrées.",
    "These charts are managed in Data Visualization and shown here automatically.": (
        "Ces graphiques sont gérés dans Visualisation des données et affichés ici automatiquement."
    ),
    "No charts are included yet. Open Data Visualization from the sidebar, create charts, and leave them included for the dashboard. You can exclude a chart there without deleting it.": (
        "Aucun graphique n’est encore inclus. Ouvrez Visualisation des données depuis le menu latéral, créez des graphiques et laissez-les inclus dans le tableau de bord. Vous pouvez en exclure un sans le supprimer."
    ),
    "Remove this dashboard-only visual.": "Supprimer ce visuel propre au tableau de bord.",
    "Automatic or custom KPI cards": "Cartes KPI automatiques ou personnalisées",
    "Show in dashboard": "Afficher dans le tableau de bord",
    "Charts are included by default. Uncheck to exclude this chart from Dashboard & KPIs without deleting it.": (
        "Les graphiques sont inclus par défaut. Décochez pour exclure ce graphique du tableau de bord sans le supprimer."
    ),
}


def t(text: str) -> str:
    """Translate one English UI string into the active language."""

    if not is_french():
        return text
    return FRENCH.get(text, text)


def tf(text: str, **values: Any) -> str:
    """Translate and interpolate one UI string."""

    translated = t(text)
    try:
        return translated.format(**values)
    except (KeyError, IndexError, ValueError):  # pragma: no cover - defensive
        return translated


def language_label(value: str) -> str:
    """Display label for a language option."""

    return value
