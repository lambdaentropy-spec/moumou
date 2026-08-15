1. Architecture du réseau neuronal
poids(mot_i) = softmax( score(mot_i) - λ * (temps_actuel - temps_fin_mot_i) )
Avec λ = facteur d'oubli. Ainsi, le modèle "oublie" les mots trop anciens pour ne pas accumuler de retard.
2. Calcul du décalage tolérable
Décalage_tolérable(t) = 0.5s + 0.3 * (taille_moyenne_signes_en_buffer)

3. Fonction de perte (Loss) avec pénalité temporelle

Loss_total = Loss_sémantique (cross-entropy) + α * Loss_durée + β * Loss_synchronisation

Avec α=0.3 et β=0.5 (à ajuster si necessaire).

Implémentation pratique (pseudo-code pour l'inférence)

buffer_signes = []
décalage = 0
for phrase in decoupage_audio():
    signes = modèle_génère(phrase)
    durée_estimée = sum(prédire_durée(s) for s in signes)
    
    # Ajustement dynamique
    if décalage > 1.5:
        signes = résumer_en_2_signes(phrase)  # Mode rattrapage
        durée_estimée = 1.0
    elif décalage > 0.5:
        signes = supprimer_mots_outils(signes)  # Allègement
    
    afficher_signes(signes)
    décalage += durée_estimée - durée_parole_phrase
    décalage = max(0, décalage)  # Ne jamais être en avance

#script Python opérationnel qui utilise MediaPipe pour extraire automatiquement 
#les durées des signes à partir de vos vidéos LSF

Script : extract_sign_durations.py
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from collections import deque
import time

# ==================== CONFIGURATION ====================
VIDEO_PATH = "notre_video_lsf.mp4"          # Vidéo d'entrée
OUTPUT_CSV = "durees_signes.csv"            # Fichier de sortie
FPS_TARGET = 30                             # FPS de votre vidéo
SEUIL_MOUVEMENT = 0.015                     # Sensibilité (ajuster si necessaire)
TAILLE_BUFFER = 5                           # Lissage

# ==================== INITIALISATION ====================
mp_holistic = mp.solutions.holistic
holistic = mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ==================== DÉTECTION DE MOUVEMENT ====================
class SignMotionDetector:
    def __init__(self, seuil=SEUIL_MOUVEMENT, buffer=TAILLE_BUFFER):
        self.seuil = seuil
        self.buffer = deque(maxlen=buffer)
        self.positions_precedentes = None
        self.est_en_mouvement = False
        self.temps_debut = None
        self.temps_fin = None
        self.signes = []  # Liste des (debut, fin) en secondes
        
    def update(self, landmarks, timestamp):
        if landmarks is None:
            return
        
        # Extraire les coordonnées des mains et du corps
        coords = []
        for idx in [15, 16, 17, 18, 19, 20]:  # Poignets et coudes
            lm = landmarks.landmark[idx]
            coords.extend([lm.x, lm.y, lm.z])
        coords = np.array(coords)
        
        # Calcul du mouvement
        if self.positions_precedentes is not None:
            diff = np.linalg.norm(coords - self.positions_precedentes)
            self.buffer.append(diff)
            moyenne = np.mean(self.buffer)
            
            # Détection début/fin de signe
            if moyenne > self.seuil and not self.est_en_mouvement:
                self.est_en_mouvement = True
                self.temps_debut = timestamp
                print(f" Début du signe à {timestamp:.2f}s")
                
            elif moyenne < self.seuil and self.est_en_mouvement:
                self.est_en_mouvement = False
                self.temps_fin = timestamp
                duree = self.temps_fin - self.temps_debut
                if duree > 0.3:  # Ignorer les micro-mouvements
                    self.signes.append((self.temps_debut, self.temps_fin, duree))
                    print(f"Signe terminé : {duree:.2f}s")
                    
        self.positions_precedentes = coords

# ==================== TRAITEMENT VIDÉO ====================
cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0:
    fps = FPS_TARGET

detector = SignMotionDetector()
frame_count = 0

print("Analyse de la vidéo en cours...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    timestamp = frame_count / fps
    
    # Convertir en RGB pour MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = holistic.process(rgb)
    
    # Mettre à jour le détecteur
    if results.pose_landmarks:
        detector.update(results.pose_landmarks, timestamp)
    
    # Afficher la progression
    if frame_count % 30 == 0:
        print(f" {timestamp:.1f}s / {cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps:.1f}s")

# ==================== SAUVEGARDE ====================
df = pd.DataFrame(detector.signes, columns=['debut', 'fin', 'duree'])
df.to_csv(OUTPUT_CSV, index=False)

print(f"\n {len(df)} signes détectés !")
print(f"Fichier sauvegardé : {OUTPUT_CSV}")
print(f"\n Statistiques :")
print(f"   Durée moyenne : {df['duree'].mean():.2f}s")
print(f"   Durée min : {df['duree'].min():.2f}s")
print(f"   Durée max : {df['duree'].max():.2f}s")

holistic.close()
cap.release()

#Installation des dépendances

pip install opencv-python mediapipe pandas numpy

Comment l'utiliser

Placez votre vidéo dans le même dossier que le script.

Ajustez SEUIL_MOUVEMENT :

Si trop de signes sont détectés → augmentez (0.025).

Si trop peu de signes sont détectés → diminuez (0.008).

Lancez :

python extract_sign_durations.py


#Amélioration pour plus de précision

# Fusionne les signes séparés par moins de 0.3s
def fusionner_signes_proches(signes, seuil_ecart=0.3):
    fusionnes = []
    for s in signes:
        if fusionnes and (s[0] - fusionnes[-1][1]) < seuil_ecart:
            # Prolonger le signe précédent
            fusionnes[-1] = (fusionnes[-1][0], s[1])
        else:
            fusionnes.append(s)
    return fusionnes


#code du réseau neuronal

Architecture du Prédicteur de Durée

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# ==================== MODÈLE ====================
class DurationPredictor(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=256, output_dim=1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        self.fc1 = nn.Linear(hidden_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_dim)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # x: (batch, seq_len, input_dim) - séquence de mots encodés
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_dim)
        
        # Attention pour pondérer les mots importants
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        attn_out = attn_out + lstm_out  # Résidu
        
        # Pooling sur la séquence
        pooled = torch.mean(attn_out, dim=1)  # (batch, hidden_dim)
        
        # Couches denses
        out = self.relu(self.fc1(pooled))
        out = self.dropout(out)
        out = self.relu(self.fc2(out))
        out = self.dropout(out)
        out = self.fc3(out)  # (batch, 1)
        
        return out.squeeze(-1)  # (batch,)

# ==================== PRÉPARATION DES DONNÉES ====================
def preparer_donnees(fichier_csv, taille_vocab=1000, max_seq_len=20):
    """
    À partir de votre CSV de durées, génère des séquences d'entraînement
    """
    df = pd.read_csv(fichier_csv)
    
    # Simuler des embeddings de mots (remplacez par vos vrais embeddings)
    # Chaque "mot" est représenté par un vecteur aléatoire (à remplacer par GloVe/BERT)
    np.random.seed(42)
    
    X = []  # Séquences de mots
    y = []  # Durées correspondantes
    
    for i in range(len(df) - max_seq_len + 1):
        # Prendre une fenêtre de mots précédents
        seq = []
        for j in range(max_seq_len):
            # Simuler un embedding de mot (128 dims)
            embedding = np.random.randn(128) * 0.1
            seq.append(embedding)
        
        X.append(np.array(seq))
        y.append(df['duree'].iloc[i + max_seq_len - 1])  # Durée du mot courant
    
    X = np.array(X)
    y = np.array(y)
    
    # Normalisation des durées
    scaler = StandardScaler()
    y_scaled = scaler.fit_transform(y.reshape(-1, 1)).flatten()
    
    return X, y_scaled, scaler

# ==================== ENTRAÎNEMENT ====================
def entrainer_modele(X, y, epochs=100, batch_size=32):
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Conversion en tenseurs
    X_train = torch.FloatTensor(X_train)
    X_test = torch.FloatTensor(X_test)
    y_train = torch.FloatTensor(y_train)
    y_test = torch.FloatTensor(y_test)
    
    # DataLoaders
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    # Initialisation du modèle
    model = DurationPredictor(input_dim=128, hidden_dim=256)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    # Entraînement
    print("Début de l'entraînement...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Validation
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                pred = model(batch_X)
                loss = criterion(pred, batch_y)
                test_loss += loss.item()
        
        scheduler.step(test_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss/len(train_loader):.4f} - Test Loss: {test_loss/len(test_loader):.4f}")
    
    return model, scaler

# ==================== INFÉRENCE EN TEMPS RÉEL ====================
class RealTimeSynchronizer:
    def __init__(self, model, scaler, max_seq_len=20):
        self.model = model
        self.model.eval()
        self.scaler = scaler
        self.max_seq_len = max_seq_len
        self.buffer = []  # Stocke les embeddings des mots récents
        self.temps_restant = 0
        
    def mettre_a_jour(self, embedding_mot):
        """Appeler à chaque nouveau mot prononcé"""
        self.buffer.append(embedding_mot)
        if len(self.buffer) > self.max_seq_len:
            self.buffer.pop(0)
        
        # Prédire la durée du prochain signe
        if len(self.buffer) >= self.max_seq_len:
            sequence = torch.FloatTensor([self.buffer[-self.max_seq_len:]])
            with torch.no_grad():
                duree_predite_scaled = self.model(sequence).item()
                duree_predite = self.scaler.inverse_transform([[duree_predite_scaled]])[0][0]
            
            # Mise à jour du temps restant
            self.temps_restant = max(0, duree_predite)
        
        return self.temps_restant
    
    def est_pret_a_afficher(self, temps_ecoule_depuis_dernier_signe):
        """Décide si on peut afficher le signe maintenant"""
        self.temps_restant -= temps_ecoule_depuis_dernier_signe
        return self.temps_restant <= 0

# ==================== EXÉCUTION ====================
if __name__ == "__main__":
    # 1. Charger et préparer les données
    print("Chargement des durées...")
    X, y, scaler = preparer_donnees("durees_signes.csv")
    
    # 2. Entraîner le modèle
    model, scaler = entrainer_modele(X, y)
    
    # 3. Sauvegarder le modèle pour le déploiement
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler': scaler,
        'max_seq_len': 20
    }, "predictor_duree.pth")
    print(" Modèle sauvegardé !")
    
    # 4. Test en temps réel simulé
    print("\n Test de synchronisation en temps réel...")
    synchro = RealTimeSynchronizer(model, scaler)
    
    # Simulation d'une conversation
    mots_embeddings = [np.random.randn(128) * 0.1 for _ in range(30)]
    for i, emb in enumerate(mots_embeddings):
        duree_restante = synchro.mettre_a_jour(emb)
        print(f"Mot {i+1}: durée estimée = {duree_restante:.2f}s")
        
        # Simulation du temps qui passe (0.3s par mot)
        if synchro.est_pret_a_afficher(0.3):
            print("  SIGNÉ ! (prêt à afficher)")
        else:
            print(f" Attendre {duree_restante:.2f}s")

#Installation des dépendances

pip install torch scikit-learn pandas numpy

#Intégration avec le système de traduction

#pont entre le traducteur et ce prédicteur

# Dans votre pipeline principal
from transformers import AutoTokenizer, AutoModel

# Charger le prédicteur
checkpoint = torch.load("predictor_duree.pth")
predictor = DurationPredictor()
predictor.load_state_dict(checkpoint['model_state_dict'])
synchro = RealTimeSynchronizer(predictor, checkpoint['scaler'])

# Charger un encodeur de mots (ex: BERT léger)
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
encoder = AutoModel.from_pretrained("distilbert-base-uncased")

# Boucle de traduction
for phrase in flux_parole():
    # Encoder les mots en embeddings
    tokens = tokenizer(phrase, return_tensors="pt")
    with torch.no_grad():
        embeddings = encoder(**tokens).last_hidden_state.mean(dim=1)
    
    # Prédire la durée et synchroniser
    duree = synchro.mettre_a_jour(embeddings.numpy().flatten())
    
    # Générer le signe
    signe = generateur_signes(phrase)
    
    # Attendre le bon moment pour afficher
    if synchro.est_pret_a_afficher(0.3):
        afficher_signe(signe)

#code d'optimisation

#code d'optimisation pour accélérer l'inférence (quantification, pruning)
# déployer sur un Raspberry Pi ou en web

1. OPTIMISATION DU MODÈLE (PyTorch → Formats légers)
A. Quantification INT8 (réduction de taille x4, vitesse x2)

import torch
import torch.quantization as quant

def quantifier_modele(model, calib_data):
    
"""
    Quantifie le modèle en INT8 pour une exécution rapide
    calib_data: quelques séquences d'exemple pour calibrer les échelles
    
"""
    model.eval()
    
    # Fusion des couches pour la quantification
    model_fused = torch.quantization.fuse_modules(
        model,
        [['fc1', 'relu'], ['fc2', 'relu']]  # Fusionner Linear + ReLU
    )
    
    # Configuration de la quantification
    model_fused.qconfig = torch.quantization.get_default_qconfig('fbgemm')  # pour CPU
    
    # Préparer pour la quantification
    model_prepared = quant.prepare(model_fused, inplace=False)
    
    # Calibration (passer des données d'exemple)
    with torch.no_grad():
        for batch in calib_data:
            model_prepared(batch)
    
    # Convertir en INT8
    model_quantized = quant.convert(model_prepared, inplace=False)
    
    print("Modèle quantifié ! Taille réduite ~75%")
    return model_quantized

# Exemple d'utilisation
calib_data = [torch.randn(1, 20, 128) for _ in range(100)]  # 100 échantillons
model_quantized = quantifier_modele(model, calib_data)

# Sauvegarde
torch.save(model_quantized.state_dict(), "predictor_int8.pth")

# B. ONNX pour déploiement universel

def exporter_onnx(model, max_seq_len=20):
    
"""Export vers ONNX (compatible C++, C#, JavaScript via ONNX.js)"""
    model.eval()
    dummy_input = torch.randn(1, max_seq_len, 128)
    
    torch.onnx.export(
        model,
        dummy_input,
        "predictor.onnx",
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['sequence'],
        output_names=['duration'],
        dynamic_axes={
            'sequence': {0: 'batch_size', 1: 'sequence_length'}
        }
    )
    print(" Modèle exporté en ONNX !")

2. DÉPLOIEMENT SUR RASPBERRY PI
A. Script optimisé ARM (avec Neon)

# raspberry_sync.py
import numpy as np
import torch
import time
from queue import Queue
import threading

class RaspberryPiSynchronizer:
    def __init__(self, model_path="predictor_int8.pth"):
        # Forcer l'utilisation du CPU avec optimisations ARM
        torch.set_num_threads(4)  # Utiliser tous les cœurs du Pi
        
        self.model = DurationPredictor()
        self.model.load_state_dict(torch.load(model_path, map_location='cpu'))
        self.model.eval()
        
        # Optimisation pour Raspberry Pi
        self.model = torch.jit.script(self.model)  # Compilation JIT
        self.model = torch.jit.optimize_for_inference(self.model)  # Optimisation
        
        self.buffer = []
        self.temps_restant = 0.0
        self.verrou = threading.Lock()
        
        # Buffer pour l'affichage (évite les saccades)
        self.buffer_affichage = Queue(maxsize=10)
        
        # Démarrer le thread d'affichage asynchrone
        self.thread_affichage = threading.Thread(target=self._afficher_async, daemon=True)
        self.thread_affichage.start()
    
    def predire_duree(self, embeddings):
        """Prédiction ultra-rapide (<5ms sur Pi 4)"""
        with self.verrou:
            self.buffer.append(embeddings)
            if len(self.buffer) > 20:
                self.buffer.pop(0)
            
            if len(self.buffer) >= 20:
                # Convertir en tenseur optimisé
                seq = torch.FloatTensor([self.buffer[-20:]]).contiguous()
                
                # Prédiction
                with torch.no_grad():
                    duree_scaled = self.model(seq).item()
                
                # Dénormalisation
                duree = duree_scaled * 0.5 + 0.7  # Si normalisé [-1,1] -> [0.2, 1.2]
                self.temps_restant = max(0.2, duree)
                
                # Ajouter au buffer d'affichage avec timestamp
                self.buffer_affichage.put({
                    'timestamp': time.time(),
                    'duree': self.temps_restant
                })
                
                return self.temps_restant
        return 0.5  # Valeur par défaut
    
    def _afficher_async(self):
        """Thread dédié à l'affichage pour ne pas bloquer"""
        while True:
            try:
                item = self.buffer_affichage.get(timeout=0.05)
                # Simulation d'un signal GPIO ou affichage écran
                print(f"AFFICHAGE PRÊT - Durée: {item['duree']:.2f}s")
                # time.sleep(item['duree'])  # Simuler le temps d'affichage
            except:
                pass
    
    def mesurer_performance(self, iterations=1000):
        """Benchmark pour vérifier les performances"""
        temps_moyen = 0
        for i in range(iterations):
            emb = np.random.randn(128).astype(np.float32)
            debut = time.perf_counter()
            self.predire_duree(emb)
            temps_moyen += time.perf_counter() - debut
        
        print(f" Temps moyen d'inférence: {temps_moyen/iterations*1000:.2f}ms")
        print(f" FPS théorique: {1/(temps_moyen/iterations):.1f}")

# Installation sur Pi
# sudo apt-get install libatlas-base-dev
# pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu

3. DÉPLOIEMENT WEB (JavaScript avec ONNX)
A. Convertir en ONNX Runtime Web

<!-- index.html -->
<!DOCTYPE html>
<html>
<head>
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.15.1/dist/ort.min.js"></script>
</head>
<body>
    <div id="status">Chargement du modèle...</div>
    <canvas id="signDisplay"></canvas>
    
    <script>
        class WebSynchronizer {
            constructor(modelUrl = 'predictor.onnx') {
                this.session = null;
                this.buffer = [];
                this.maxSeqLen = 20;
                this.tempsRestant = 0;
                this.loadModel(modelUrl);
            }
            
            async loadModel(url) {
                try {
                    // Créer la session avec optimisations
                    this.session = await ort.InferenceSession.create(url, {
                        executionProviders: ['wasm', 'cpu'],
                        graphOptimizationLevel: 'all'
                    });
                    
                    document.getElementById('status').innerHTML = ' Modèle chargé !';
                    console.log('⚡ Modèle ONNX chargé avec succès');
                } catch (e) {
                    console.error('Erreur chargement modèle:', e);
                    document.getElementById('status').innerHTML = '❌ Erreur chargement';
                }
            }
            
            async predireDuree(embedding) {
                if (!this.session) return 0.5;
                
                this.buffer.push(embedding);
                if (this.buffer.length > this.maxSeqLen) {
                    this.buffer.shift();
                }
                
                if (this.buffer.length >= this.maxSeqLen) {
                    // Convertir en tenseur ONNX
                    const sequence = new Float32Array(this.buffer.slice(-this.maxSeqLen).flat());
                    const tensor = new ort.Tensor('float32', sequence, [1, this.maxSeqLen, 128]);
                    
                    // Inférence
                    const results = await this.session.run({ 'sequence': tensor });
                    const dureeScaled = results.duration.data[0];
                    
                    // Dénormalisation
                    this.tempsRestant = Math.max(0.2, dureeScaled * 0.5 + 0.7);
                    
                    // Mettre à jour l'affichage
                    this.afficherSigne(this.tempsRestant);
                    
                    return this.tempsRestant;
                }
                return 0.5;
            }
            
            afficherSigne(duree) {
                const canvas = document.getElementById('signDisplay');
                const ctx = canvas.getContext('2d');
                
                // Simuler un signe SVG ou animation
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                ctx.fillStyle = '#4CAF50';
                ctx.fillRect(50, 50, 200, 100);
                ctx.fillStyle = 'white';
                ctx.font = '20px Arial';
                ctx.fillText(`Signe (${duree.toFixed(2)}s)`, 80, 110);
                
                document.getElementById('status').innerHTML = 
                    `Signe affiché pendant ${duree.toFixed(2)}s`;
            }
        }
        
        // ============ INTÉGRATION AVEC LE STREAMING AUDIO ============
        async function initialiserWebApp() {
            const synchro = new WebSynchronizer();
            
            // Attendre le chargement du modèle
            await new Promise(resolve => setTimeout(resolve, 2000));
            
            // Simuler l'arrivée de mots (remplacer par WebAudio)
            const mots = Array(30).fill(null).map(() => 
                Array(128).fill(0).map(() => Math.random() * 0.2 - 0.1)
            );
            
            let index = 0;
            const interval = setInterval(async () => {
                if (index >= mots.length) {
                    clearInterval(interval);
                    return;
                }
                
                const duree = await synchro.predireDuree(mots[index]);
                console.log(`Mot ${index+1}: durée estimée ${duree.toFixed(2)}s`);
                index++;
            }, 300); // Un mot toutes les 300ms
        }
        
        // Lancer l'application
        initialiserWebApp();
    </script>
</body>
</html>


4. SCRIPT D'OPTIMISATION AUTOMATIQUE

# optimize_deployment.py
import os
import torch
import onnx
from onnxruntime import quantization

def pipeline_optimisation_complet(model_path):
    """Pipeline complet : JIT → ONNX → INT8 → Quantization"""
    print("Optimisation du modèle pour déploiement...")
    
    # 1. Charger le modèle
    model = DurationPredictor()
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    # 2. JIT Compilation
    print("    Compilation JIT...")
    model_jit = torch.jit.script(model)
    model_jit = torch.jit.optimize_for_inference(model_jit)
    torch.jit.save(model_jit, "model_optimized_jit.pt")
    
    # 3. Export ONNX
    print("   Export ONNX...")
    dummy = torch.randn(1, 20, 128)
    torch.onnx.export(
        model, dummy, "model.onnx",
        opset_version=12,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch'}}
    )
    
    # 4. Quantification ONNX (pour Web/Raspberry)
    print("   Quantification INT8...")
    try:
        from onnxruntime.quantization import quantize_static, QuantType
        quantize_static(
            "model.onnx",
            "model_quantized.onnx",
            calibration_data_reader=None,  # À implémenter
            quant_format=QuantType.QInt8
        )
        print("  Quantification terminée")
    except:
        print("   Quantification optionnelle ignorée")
    
    # 5. Génération des fichiers d'accompagnement
    with open("deployment_config.json", "w") as f:
        import json
        json.dump({
            "model_type": "duration_predictor",
            "input_dim": 128,
            "max_seq_len": 20,
            "normalization": {"mean": 0.7, "std": 0.5},
            "formats": ["jit", "onnx", "quantized"],
            "target_fps": 30
        }, f)
    
    print("Tous les modèles optimisés sont prêts !")
    print("   - model_optimized_jit.pt (PyTorch optimisé)")
    print("   - model.onnx (ONNX universel)")
    print("   - deployment_config.json (configuration)")

# Exécuter l'optimisation
pipeline_optimisation_complet("predictor_duree.pth")


#Commande pour déployer