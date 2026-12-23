# Neural Game of Life

**Simulation d'automate cellulaire avec réseau de neurones**

Arnold Ulrich Kamgaing Koudjou — Université du Québec à Trois-Rivières (UQTR)

Python · NumPy · Scikit-learn · Matplotlib

Ce projet étudie le remplacement du comptage exact des huit voisins d'une cellule par un modèle de réseau neuronal (MLPRegressor). Cette démonstration indépendante a été préparée pour le portfolio avec assistance de ChatGPT, à partir de la méthode du travail universitaire. Le squelette pédagogique fourni par l'enseignant et le notebook de remise original ne sont pas publiés.

## Résultats vérifiés

| Métrique | Valeur |
|---|---:|
| MSE sur les 20 exemples synthétiques de test | 0,0203 |
| R² sur le même test | 0,9884 |
| Comptages arrondis exacts sur les 256 voisinages possibles | 255 / 256 |
| Cellules différentes après 20 générations (grille 64 × 64) | 27,51 % |

Le test exhaustif des 256 configurations comprend des exemples susceptibles d'avoir servi à l'entraînement : ce n'est pas un second test indépendant. La divergence illustre comment une rare erreur de comptage peut se propager au fil des générations.

![Comparaison des simulations](comparison.png)

![Évolution des différences entre les grilles](divergence.png)

## Méthode

- Générer 100 exemples binaires de huit entrées, avec pour cible leur somme.
- Diviser les observations en 80 % entraînement et 20 % test (graine 42).
- Entraîner un MLP à une couche cachée de huit neurones.
- Comparer deux modes du jeu de la vie : comptage exact et comptage estimé, arrondi et borné entre 0 et 8.
- Appliquer les mêmes règles de survie et de naissance aux deux modes.
- Tester un oscillateur classique et comparer l'évolution des deux grilles initialisées avec la même graine.

Le projet universitaire original utilisait une grille de 100 × 100 et une animation. La démonstration publique utilise une grille de 64 × 64, une extraction vectorisée des voisinages et une comparaison sur 20 générations.

## Exécuter

```bash
git clone https://github.com/ArnoldKamgaing/Neural-Game-of-Life.git
cd Neural-Game-of-Life
python -m pip install -r requirements.txt
python neural_game_of_life.py
```

Le script réentraîne le modèle, vérifie l'oscillateur et génère les deux illustrations. Les résultats ci-dessus ont été reproduits lors de la vérification locale ; de légères variations selon la version des dépendances sont possibles.

[Portfolio GitHub](https://github.com/ArnoldKamgaing) · [LinkedIn](https://www.linkedin.com/in/arnold-ulrich-kamgaing-koudjou-b89a03328)
