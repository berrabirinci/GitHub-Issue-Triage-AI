# GitHub Issue Triage AI

GitHub issue'larını metin içeriğine göre dört kategoriye ayıran bir makine öğrenmesi projesi: `bug`, `feature request`, `documentation` ve `question`.

Model, issue başlığı ve açıklamasından TF-IDF özellikleri çıkarıp Logistic Regression ile kategori tahmini yapar. Eğitim deneyleri MLflow ile kaydedilir. Tahminler öneri niteliğindedir; GitHub issue'suna yorum olarak yazılır ve etiketi otomatik değiştirmez.

## Veri toplama

Issue verileri GitHub API'si üzerinden toplanır. Ham ve işlenmiş veri dosyaları `data/raw/` ve `data/processed/` klasörlerinde tutulur. GitHub token'ını kod veya dosyalara eklemeyin; yerel çalıştırmada `GITHUB_TOKEN` ortam değişkeni olarak kullanın.

## Başka bir GitHub deposunda kullanma

Bu depodaki reusable workflow'u başka bir depodan çağırabilirsiniz. Yeni issue açılınca model kategori önerisini issue'ya yorum olarak ekler.

1. Kullanacağınız depoda **Add file → Create new file** seçin.
2. Dosya adını `.github/workflows/issue-triage.yml` yapın.
3. Aşağıdaki içeriği kopyalayıp dosyaya ekleyin.
4. **Commit changes** ile varsayılan dala gönderin.
5. Depoda yeni bir issue açıp **Actions** sekmesinden çalışmayı kontrol edin.

```yaml
name: Suggest issue category

on:
  issues:
    types: [opened]

permissions:
  contents: read
  issues: write

jobs:
  classify:
    uses: berrabirinci/GitHub-Issue-Triage-AI/.github/workflows/suggest-issue-category.yml@main
    with:
      issue_title: ${{ github.event.issue.title }}
      issue_body: ${{ github.event.issue.body || '' }}
      issue_url: ${{ github.event.issue.html_url }}
    secrets:
      gh_token: ${{ secrets.GITHUB_TOKEN }}
```

Kişisel erişim token'ı oluşturmanız gerekmez; workflow hedef deponun `GITHUB_TOKEN`'ını kullanır. `issues: write` izni yorum bırakabilmesi için gereklidir. Bu workflow yalnızca eklendikten sonra açılan yeni issue'larda çalışır; eski issue'lar geriye dönük işlenmez.

GitHub organizasyonunuzun Actions ayarları herkese açık reusable workflow'ların kullanımını kısıtlıyorsa, depo yöneticisinin buna izin vermesi gerekir.

## Yerel geliştirme

Bağımlılıkları Poetry ile kurun:

```powershell
poetry install
```

Eğitilmiş modelle yerel tahmin almak için:

```powershell
poetry run python -m src.models.predict --title "Application crashes when loading a CSV file" --body "The application crashes when I import a CSV file."
```

## FastAPI ve Docker

API, kaydedilmiş sınıflandırıcıyı yükleyip issue için kategori önerisi döndürür. GitHub etiketlerini değiştirmez.

### Poetry ile yerel çalıştırma

```powershell
poetry lock
poetry install
poetry run uvicorn src.api.main:app --reload
```

Etkileşimli API sayfası için `http://127.0.0.1:8000/docs` adresini açın. Durum kontrolü `GET /health`; tahmin isteği `POST /predict` adresindedir:

```json
{
  "title": "Clarify the authentication setup instructions",
  "body": "The setup steps do not explain how to configure the access token."
}
```

Başarılı yanıt şu biçimdedir:

```json
{
  "category": "documentation"
}
```

### Docker ile derleme ve çalıştırma

Model dosyasının bulunduğu proje ana klasöründe şu komutları çalıştırın:

```powershell
docker build -t github-issue-triage .
docker run --rm -p 8000:8000 github-issue-triage
```

Ardından `http://127.0.0.1:8000/docs` adresini açın. Docker imajına kaydedilmiş model ve API çalışma bağımlılıkları eklenir; ham/işlenmiş veri dosyaları ve yerel MLflow takip veritabanı eklenmez.
