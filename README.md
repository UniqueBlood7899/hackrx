# LLM-Powered Query-Retrieval System

A general-purpose intelligent document processing and query answering system that can analyze various document types (PDF, DOCX, TXT) and answer questions using advanced retrieval techniques and LLM processing.

## Features

- **Universal Document Processing**: Supports PDF, DOCX, and TXT formats
- **Advanced Text Chunking**: Intelligent chunking with multiple strategies (structure-based, paragraph-based, sentence-based)
- **Multi-Modal Retrieval**: Combines semantic search (embeddings), TF-IDF, and BM25 for optimal relevance
- **LLM Integration**: Supports Google Gemini and OpenAI models with fallback rule-based answers
- **General Purpose**: Works across different document domains (scientific papers, legal documents, insurance policies, etc.)


## Quick Start

### Prerequisites

- Python 3.9 or higher
- Virtual environment (recommended)

### Setup

1. **Clone and navigate to the project directory**
   ```bash
   cd /path/to/your/project
   ```

2. **Create and activate virtual environment**
   ```bash
   python3 -m venv env
   source env/bin/activate  # On Windows: env\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip3 install -r requirements.txt
   ```


5. **Start the server**
   ```bash
   # Terminal 1:
   python3 main.py
   ```

6. **Set up ngrok for public access**
   ```bash
   # Terminal 2:
   ngrok http 8000
   ```

   **Link to be submitted for evaluation:**
   ```
   "<ngrok-hosted-https-link>/hackrx/run"
   ```


## Testing (Optional)

### Download Test Document
One of the PDFs they are using is "principia_newton.pdf" which can be downloaded from:
```
https://hackrx.blob.core.windows.net/assets/principia_newton.pdf?sv=2023-01-03&st=2025-07-28T07%3A20%3A32Z&se=2026-07-29T07%3A20%3A00Z&sr=b&sp=r&sig=V5I1QYyigoxeUMbnUKsdEaST99F5%2FDfo7wpKg9XXF5w%3D
```

Keep this file in the same directory and run the test:

```bash
# Terminal 3:
python3 test_local_pdf.py
```


## Leaderboard Status

**Current Performance Metrics:**
- **Position**: 707
- **Overall Points**: 14.00
- **Overall Accuracy**: 2.11%
- **Submission Cooldown**: 24 hours

*(Note: Metrics updated after each submission)*

## Development

### Project Structure
```
project/
├── main.py              # Main FastAPI application
├── config.py            # Configuration settings
├── test_local_pdf.py    # Testing script
├── requirements.txt     # Python dependencies
├── .env                 # Environment variables (not in git)
├── .env.example         # Environment template
├── .gitignore           # Git ignore rules
├── README.md            # This file
└── env/                 # Virtual environment (not in git)
```

### Adding New Features
1. Extend `DocumentProcessor` for new file types
2. Add chunking strategies in `AdvancedTextChunker`
3. Implement new retrieval methods in `UniversalRetriever`
4. Customize prompts in `GeneralLLMProcessor`

### Testing New Documents
1. Place document in project directory
2. Update `test_local_pdf.py` with relevant questions
3. Run test suite
4. Analyze accuracy metrics

## Troubleshooting

### Common Issues

1. **Module Import Errors**
   ```bash
   pip3 install --upgrade pip
   pip3 install -r requirements.txt
   ```

2. **PDF Processing Errors**
   - Ensure pypdf is properly installed
   - Check document accessibility and format

3. **API Key Issues**
   - Verify API keys in `.env` file
   - Check API quotas and permissions

4. **Memory Issues**
   - Reduce `CHUNK_SIZE` for large documents
   - Decrease `MAX_WORKERS` on limited systems

### Performance Tuning

1. **For Better Accuracy**
   - Increase chunk overlap
   - Use higher-quality embeddings model
   - Tune retrieval weights

2. **For Better Speed**
   - Reduce chunk size
   - Use simpler embedding models
   - Implement result caching

## Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature-name`
3. Commit changes: `git commit -am 'Add feature'`
4. Push branch: `git push origin feature-name`
5. Submit pull request

## License

This project is developed for the HackRX hackathon competition.

---

**Happy Querying! 🚀**