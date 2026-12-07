# Diyabet Veri Seti Üzerinde Boyut İndirgeme ve Sınıflandırma Karşılaştırması

Bu çalışmada UCI Machine Learning Repository üzerinden alınan **Diabetes 130-US Hospitals (1999–2008)** veri seti üzerinde üç farklı boyut indirgeme yaklaşımını (**PCA**, **LDA** ve **Autoencoder**) uygulayıp sınıflandırma performanslarını karşılaştırdım.

## Yaptığım İşlemler

1. **Veri Ön İşleme:**
   - Eksik veri oranı çok yüksek olan (`weight`, `payer_code`, `medical_specialty`) ve sabit değer içeren (`examide`, `citoglipton`) sütunları veri setinden çıkardım.
   - `max_glu_serum` ve `A1Cresult` sütunlarındaki boş değerleri "test yapılmadı" (`None`) olarak doldurdum.
   - Yaş aralıklarını sayısal orta noktalara çevirdim ve 700'den fazla farklı değer içeren ICD-9 tanı kodlarını (`diag_1`, `diag_2`, `diag_3`) 9 ana klinik grupta topladım.
   - Veri setinden katmanlı örnekleme (`stratify`) ile 20.000 kayıt alıp %80 eğitim (16.000) ve %20 test (4.000) olarak ayırdım.
   - Veri sızıntısını önlemek için ölçeklendirme (`StandardScaler`), kodlama (`OneHotEncoder`) ve boyut indirgeme adımlarını yalnızca eğitim verisi üzerinde öğrettim.

2. **PCA + KNN ve LDA + KNN:**
   - Denetimsiz boyut indirgeme için **PCA** (varyansın %85'ini koruyacak şekilde 67 bileşen) ve denetimli boyut indirgeme için **LDA** (3 sınıf için 2 bileşen) uyguladım.
   - İndirgenmiş uzaylar üzerinde 5 katlı çapraz doğrulama (`StratifiedKFold`) ve `GridSearchCV` ile Macro F1 skoruna göre en iyi `k` değerini belirledim.

3. **Autoencoder + Logistic Regression:**
   - Doğrusal olmayan boyut indirgeme için Keras ile bir **Autoencoder** mimarisi (`64 -> 32 -> 16 -> 32 -> 64`) kurup 40 epoch boyunca yalnızca eğitim verisiyle eğittim (doğrulama kaybı `0.9401` seviyesinden `0.4943` seviyesine düştü).
   - Encoder katmanından elde ettiğim 16 boyutlu temsiller üzerine **Logistic Regression** uygulayarak sonuçları önceki modellerle kıyasladım.

## Deney Sonuçları

Test seti (4.000 örnek: `<30`: 447, `>30`: 1.397, `NO`: 2.156) üzerinde elde ettiğim karşılaştırma sonuçları:

| Yöntem | İndirgenmiş Boyut | En İyi k | CV Macro F1 | Test Accuracy | Test Precision (W) | Test Recall (W) | Test F1 (Weighted) | Test F1 (Macro) | Test ROC-AUC (OvR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PCA + KNN** | 67 | 5 | 0.3584 | 0.4768 | 0.4532 | 0.4768 | 0.4636 | 0.3498 | 0.5376 |
| **LDA + KNN** | 2 | 11 | 0.3834 | 0.5230 | 0.4950 | 0.5230 | 0.4992 | 0.3913 | 0.5875 |
| **Autoencoder + LogReg** | 16 | - | - | 0.5367 | 0.4261 | 0.5367 | 0.3972 | 0.2530 | 0.5611 |

### Sınıf Bazlı F1-Skorları

| Yöntem | `<30` (F1) | `>30` (F1) | `NO` (F1) |
| :--- | :---: | :---: | :---: |
| **PCA + KNN** | 0.07 | 0.38 | 0.60 |
| **LDA + KNN** | 0.14 | 0.39 | 0.64 |
| **Autoencoder + LogReg** | 0.00 | 0.06 | 0.70 |

## Sonuçların Değerlendirilmesi

- **En Dengeli Model (LDA + KNN):** Veriyi yalnızca **2 boyuta** indirgemesine rağmen en yüksek **Weighted F1 (0.4992)**, **Macro F1 (0.3913)** ve **ROC-AUC (0.5875)** değerlerini elde ettim. LDA denetimli bir yöntem olduğu için boyut indirgerken doğrudan sınıf ayrımını optimize etti ve bu durum KNN'in performansını belirgin şekilde artırdı.
- **PCA + KNN:** Varyansın %85'ini korumak için 67 bileşen gerekti. Hem yüksek boyutun KNN'deki mesafe hesabını zorlaştırması hem de PCA'nın sınıf etiketlerini kullanmaması nedeniyle en düşük doğruluk (**0.4768**) ve ROC-AUC (**0.5376**) bu modelde çıktı.
- **Autoencoder + Logistic Regression:** En yüksek Test Accuracy değerini (**0.5367**) vermesine rağmen sınıf bazlı rapora bakıldığında çoğunluk sınıfı olan `NO` sınıfına aşırı yöneldiği (`Recall: 0.97`) ve azınlık sınıfı olan `<30` için hiç doğru tahmin üretemediği (`F1: 0.00`) görüldü. Bu nedenle Macro F1 skoru **0.2530** seviyesinde kaldı. Sınıf dengesizliği olan veri setlerinde yalnızca Accuracy metriğine bakmanın yanıltıcı olabileceğini bu deneyde net şekilde gözlemledim.

## Kurulum ve Çalıştırma

Google Colab veya yerel ortamda çalıştırmak için:

```bash
pip install ucimlrepo scikit-learn pandas numpy matplotlib seaborn tensorflow
