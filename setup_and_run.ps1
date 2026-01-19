# RAG System Setup & Execution Script
# Automates the complete pipeline workflow
# Run: powershell -ExecutionPolicy Bypass -File setup_and_run.ps1

param(
    [string]$PineconeApiKey = "",
    [switch]$SkipInstall = $false,
    [switch]$ChunkOnly = $false,
    [switch]$NoUpload = $false,
    [switch]$InteractiveChat = $false
)

# Colors for output
$Success = "Green"
$Error = "Red"
$Info = "Cyan"
$Warning = "Yellow"

Write-Host "=" -NoNewline -ForegroundColor $Info
Write-Host ("=" * 69) -ForegroundColor $Info
Write-Host "🚀 RAG System - Automated Setup & Execution" -ForegroundColor $Info
Write-Host "=" -NoNewline -ForegroundColor $Info
Write-Host ("=" * 69) -ForegroundColor $Info
Write-Host ""

# Step 1: Check Prerequisites
Write-Host "📋 Step 1: Checking Prerequisites..." -ForegroundColor $Info

# Check Python
try {
    $pythonVersion = python --version 2>&1
    Write-Host "  ✅ Python found: $pythonVersion" -ForegroundColor $Success
} catch {
    Write-Host "  ❌ Python not found. Please install Python 3.9+" -ForegroundColor $Error
    exit 1
}

# Check MinerU outputs
$mineruOutputs = Get-ChildItem -Path "mineru_output" -Recurse -Filter "*_content_list.json" -ErrorAction SilentlyContinue
if ($mineruOutputs) {
    Write-Host "  ✅ Found $($mineruOutputs.Count) MinerU output file(s)" -ForegroundColor $Success
} else {
    Write-Host "  ⚠️  No MinerU outputs found in mineru_output/" -ForegroundColor $Warning
    Write-Host "     Make sure to parse PDFs with MinerU first!" -ForegroundColor $Warning
}

# Check Google credentials
if (Test-Path "gen-lang-client-0586546486-fabfa51373ae.json") {
    Write-Host "  ✅ Google Cloud credentials found" -ForegroundColor $Success
} else {
    Write-Host "  ⚠️  Google Cloud credentials not found" -ForegroundColor $Warning
}

Write-Host ""

# Step 2: Install Dependencies
if (-not $SkipInstall) {
    Write-Host "📦 Step 2: Installing Dependencies..." -ForegroundColor $Info
    
    try {
        pip install -r requirements.txt --quiet
        Write-Host "  ✅ Dependencies installed successfully" -ForegroundColor $Success
    } catch {
        Write-Host "  ❌ Failed to install dependencies" -ForegroundColor $Error
        Write-Host "     Try manually: pip install -r requirements.txt" -ForegroundColor $Warning
        exit 1
    }
} else {
    Write-Host "📦 Step 2: Skipping installation (--SkipInstall flag)" -ForegroundColor $Info
}

Write-Host ""

# Step 3: Configure Environment
Write-Host "🔧 Step 3: Configuring Environment..." -ForegroundColor $Info

# Set Pinecone API key
if ($PineconeApiKey) {
    $env:PINECONE_API_KEY = $PineconeApiKey
    Write-Host "  ✅ Pinecone API key set from parameter" -ForegroundColor $Success
} elseif ($env:PINECONE_API_KEY) {
    Write-Host "  ✅ Pinecone API key already set in environment" -ForegroundColor $Success
} else {
    Write-Host "  ⚠️  Pinecone API key not set!" -ForegroundColor $Warning
    $apiKey = Read-Host "  Enter your Pinecone API key (or press Enter to skip)"
    if ($apiKey) {
        $env:PINECONE_API_KEY = $apiKey
        Write-Host "  ✅ Pinecone API key set" -ForegroundColor $Success
    } else {
        Write-Host "  ❌ Cannot proceed without Pinecone API key" -ForegroundColor $Error
        Write-Host "     Get your key from: https://app.pinecone.io/" -ForegroundColor $Info
        exit 1
    }
}

# Set Pinecone environment
if (-not $env:PINECONE_ENVIRONMENT) {
    $env:PINECONE_ENVIRONMENT = "us-east-1"
    Write-Host "  ✅ Pinecone environment set to: us-east-1" -ForegroundColor $Success
}

Write-Host ""

# Step 4: Run Pipeline
if ($ChunkOnly) {
    Write-Host "📝 Step 4: Running Chunker Only..." -ForegroundColor $Info
    Write-Host ""
    python mineru_chunker.py
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host ""
        Write-Host "✅ Chunking completed successfully!" -ForegroundColor $Success
        Write-Host "   Output saved to: chunking/chunks.json" -ForegroundColor $Info
    } else {
        Write-Host ""
        Write-Host "❌ Chunking failed!" -ForegroundColor $Error
        exit 1
    }
} else {
    Write-Host "🚀 Step 4: Running Full Pipeline..." -ForegroundColor $Info
    Write-Host ""
    
    if ($NoUpload) {
        python rag_pipeline.py --no-upload
    } else {
        python rag_pipeline.py
    }
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host ""
        Write-Host "✅ Pipeline completed successfully!" -ForegroundColor $Success
    } else {
        Write-Host ""
        Write-Host "❌ Pipeline failed!" -ForegroundColor $Error
        exit 1
    }
}

Write-Host ""

# Step 5: Launch Chatbot (Optional)
if ($InteractiveChat) {
    Write-Host "💬 Step 5: Launching Interactive Chatbot..." -ForegroundColor $Info
    Write-Host ""
    python rag_chatbot.py
} else {
    Write-Host "💬 Next Steps:" -ForegroundColor $Info
    Write-Host "   To start asking questions, run:" -ForegroundColor $Info
    Write-Host "   python rag_chatbot.py" -ForegroundColor $Success
    Write-Host ""
    Write-Host "   Or for a single question:" -ForegroundColor $Info
    Write-Host "   python rag_chatbot.py --query 'Your question here'" -ForegroundColor $Success
}

Write-Host ""
Write-Host "=" -NoNewline -ForegroundColor $Info
Write-Host ("=" * 69) -ForegroundColor $Info
Write-Host "🎉 Setup Complete!" -ForegroundColor $Success
Write-Host "=" -NoNewline -ForegroundColor $Info
Write-Host ("=" * 69) -ForegroundColor $Info
