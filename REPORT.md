# Sugarcane Disease Detection – Project Report

## Aim
- **Detect** common sugarcane leaf problems from photos used in this project.
- **Tell the farmer what it is**, how it happens, and **how to manage it** with both organic and inorganic options.
- **Estimate severity** (how much of the leaf looks affected) in simple terms: Mild, Moderate, Severe.

## Abstract
This project trains an image‑based classifier to recognize five conditions found on sugarcane leaves: `Healthy`, `Mosaic`, `Red Rot`, `Rust`, and `Yellowing`. For each prediction, the system gives a short description and practical management advice (organic and inorganic). A simple severity estimate helps prioritize action.

## Diseases/Pests Covered in This Project
Only the five classes actually used during training are included below.

### 1) Healthy
- **What it means**: No visible signs of disease; normal leaf color and texture.
- **Why it matters**: Keep the crop in this state by preventing stress and monitoring regularly.
- **Management**
  - **Organic**: Good agronomy—clean seed setts, balanced fertilization based on soil tests, proper irrigation and drainage, field sanitation.
  - **Inorganic**: Not required.

### 2) Mosaic (Sugarcane Mosaic Virus – SMV)
- **What you see**: Light and dark green mosaic or mottled patterns on leaves; reduced vigor and stunted growth in severe cases.
- **How it spreads**: Mainly through infected planting material and aphid vectors. Weeds can host the virus.
- **Favorable conditions**: Presence of vectors and use of infected setts.
- **Management**
  - **Organic**: Rogue and destroy infected plants early; keep fields weed‑free; encourage natural enemies of aphids; use certified virus‑free seed setts.
  - **Inorganic**: Vector management when aphids are present—Imidacloprid 17.8% SL at about 0.3 ml/L as a foliar spray. Note: There is no direct “cure” for the virus; the goal is vector suppression and clean seed.

### 3) Red Rot (Colletotrichum falcatum)
- **What you see**: Reddish lesions with white patches on internal stalk tissues; leaves may yellow/dry; characteristic sour smell in infected stalks. On leaves, reddish streaks/lesions can appear in advanced stages.
- **How it spreads**: Through infected seed cane, crop residues, and water movement.
- **Favorable conditions**: Waterlogging, poor drainage, susceptible varieties, and stressed crops.
- **Management**
  - **Organic**: Treat seed setts with Trichoderma harzianum; improve field drainage; remove and destroy infected clumps; rotate crops.
  - **Inorganic**: Carbendazim 50% WP at ~1 g/L (sett treatment); Propiconazole 25% EC at ~0.1% as a spray at early symptoms. Always follow local label directions and PPE.

### 4) Rust (Puccinia species)
- **What you see**: Small yellow/orange to brown pustules on the leaf surface; leaves may dry prematurely; yield loss if severe.
- **How it spreads**: Wind‑borne spores; survives on residues and volunteer plants.
- **Favorable conditions**: Dense, humid canopy; high nitrogen; warm conditions.
- **Management**
  - **Organic**: Remove severely affected leaves to reduce inoculum; improve air circulation; avoid excessive nitrogen.
  - **Inorganic**: Propiconazole 25% EC at ~0.1% spray; Hexaconazole 5% EC at ~0.1% spray, repeat after 10–14 days if needed.

### 5) Yellowing (Nutrient stress or vector‑associated yellow leaf)
- **What you see**: General yellowing or striping on leaves; may be due to nutrient deficiency or sometimes viral issues linked to vectors.
- **How it spreads/occurs**: Often nutritional (deficiency of N, Fe, Mg, etc.), water stress, or poor drainage. If viral, vectors like aphids can be involved.
- **Management**
  - **Organic**: Correct nutrition through foliar micronutrients and organic amendments based on soil/leaf tests; improve drainage and reduce stress.
  - **Inorganic**: When vectors are suspected, Imidacloprid 17.8% SL at ~0.3 ml/L for vector control; otherwise apply the required mineral nutrients per soil test recommendations.

> Important: Chemical names and doses are indicative from the project’s knowledge base. Always follow local labels and regulations, and use recommended PPE.

## Severity Analysis (Simple Explanation)
- The app highlights the most affected parts of the leaf and estimates the **percentage area** that seems impacted.
- It then labels the situation as:
  - **Mild**: small area affected (less than about 15%).
  - **Moderate**: noticeable area affected (about 15–40%).
  - **Severe**: large area affected (more than about 40%).
- This helps decide urgency: severe cases may need faster action.

## Project Overview (High Level)
- **Data**: Sugarcane leaf photos for the five classes above.
- **Model use**: The app compares your photo with what it has learned and returns the best‑matching label.
- **Output**: Problem name, confidence, simple severity level, and practical remedies (organic and inorganic).
- **Interface**: A simple web page to upload a photo and view guidance; also a small chatbot for follow‑up questions.

## Results (Fill after your latest run)
- Best validation accuracy: ____________
- Example labels correctly identified during testing: Healthy / Mosaic / Red Rot / Rust / Yellowing.

## Advantages
- **Action‑oriented** guidance (not just a label).
- **Farmer‑friendly** summaries with both organic and inorganic options.
- **Lightweight** to run and easy to use via a browser.

## Limitations & Next Steps
- Yellowing can have many causes—local confirmation and soil testing are important.
- The app currently focuses on 5 classes; more classes can be added with more images.
- Future additions: clearer photo tips, more local languages, and per‑class examples.

## How to Use (Quick)
- Open the web page, upload a leaf photo, and read the result with suggested actions.
- For chemical use, always read the local product label and follow safety guidance.
