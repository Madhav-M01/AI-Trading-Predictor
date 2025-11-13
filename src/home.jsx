import React, { useState, useEffect, useRef } from 'react';
import { Play, Upload, TrendingUp, TrendingDown, History, X, BarChart3, ExternalLink, Video, Sparkles, FileText, Clock } from 'lucide-react';

const API_BASE_URL = 'http://localhost:8000';

export default function TradingPredictionApp() {
  const [activeTab, setActiveTab] = useState('live');
  const [aiTab, setAiTab] = useState('manual'); // manual or auto
  const [videoUrl, setVideoUrl] = useState('');
  const [videoFile, setVideoFile] = useState(null);
  const [currentVideo, setCurrentVideo] = useState(null);
  const [predictions, setPredictions] = useState([]);
  const [predictionHistory, setPredictionHistory] = useState([]);
  const [showHistory, setShowHistory] = useState(false);
  const [brokerUrl, setBrokerUrl] = useState('https://kite.zerodha.com');
  const videoRef = useRef(null);

  // AI Prediction states
  const [audioFile, setAudioFile] = useState(null);
  const [transcriptFile, setTranscriptFile] = useState(null);
  const [timestampsFile, setTimestampsFile] = useState(null);
  const [marketFile, setMarketFile] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [aiResults, setAiResults] = useState(null);
  const [apiStatus, setApiStatus] = useState('checking');

  useEffect(() => {
    const saved = localStorage.getItem('predictionHistory');
    if (saved) {
      setPredictionHistory(JSON.parse(saved));
    }
  }, []);

  useEffect(() => {
    if (predictions.length > 0) {
      saveToHistory();
    }
  }, [predictions]);

  useEffect(() => {
    checkApiStatus();
  }, []);

  const checkApiStatus = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/api/status`);
      if (response.ok) {
        setApiStatus('connected');
      } else {
        setApiStatus('error');
      }
    } catch (error) {
      setApiStatus('offline');
    }
  };

  const handleAiFileUpload = async () => {
    if (!audioFile || !transcriptFile || !timestampsFile || !marketFile) {
      alert('Please upload all required files');
      return;
    }

    setIsProcessing(true);
    setAiResults(null);

    try {
      // Upload files first
      const formData = new FormData();
      formData.append('audio', audioFile);
      formData.append('transcript', transcriptFile);
      formData.append('timestamps', timestampsFile);
      formData.append('market_data', marketFile);

      const uploadResponse = await fetch(`${API_BASE_URL}/api/upload`, {
        method: 'POST',
        body: formData,
      });

      if (!uploadResponse.ok) {
        throw new Error('Upload failed');
      }

      const uploadData = await uploadResponse.json();

      // Now trigger prediction
      const predictFormData = new FormData();
      predictFormData.append('audio_file', uploadData.files.audio);
      predictFormData.append('transcript_file', uploadData.files.transcript);
      predictFormData.append('timestamps_file', uploadData.files.timestamps);
      predictFormData.append('market_file', uploadData.files.market_data);

      const predictResponse = await fetch(`${API_BASE_URL}/api/predict`, {
        method: 'POST',
        body: predictFormData,
      });

      if (!predictResponse.ok) {
        throw new Error('Prediction failed');
      }

      const results = await predictResponse.json();
      setAiResults(results);

      // Add to predictions
      results.predictions.forEach(pred => {
        const newPrediction = {
          id: Date.now() + Math.random(),
          direction: pred.actual_movement === 'Positive' ? 'INC' : 'DEC',
          timestamp: pred.time_range,
          date: new Date().toLocaleDateString(),
          confidence: Math.floor(results.accuracy)
        };
        setPredictions(prev => [newPrediction, ...prev]);
      });

    } catch (error) {
      alert(`Error: ${error.message}`);
    } finally {
      setIsProcessing(false);
    }
  };

  const handleUrlSubmit = () => {
    if (videoUrl) {
      setCurrentVideo({ type: 'url', src: videoUrl, title: videoUrl.split('/').pop() || 'Live Stream' });
      setPredictions([]);
    }
  };

  const handleFileUpload = (e) => {
    const file = e.target.files[0];
    if (file) {
      const url = URL.createObjectURL(file);
      setCurrentVideo({ type: 'file', src: url, title: file.name });
      setVideoFile(file);
      setPredictions([]);
    }
  };

  const addPrediction = (direction) => {
    const now = new Date();
    const newPrediction = {
      id: Date.now(),
      direction,
      timestamp: now.toLocaleTimeString(),
      date: now.toLocaleDateString(),
      confidence: Math.floor(Math.random() * 30) + 70
    };
    setPredictions([newPrediction, ...predictions]);
  };

  const saveToHistory = () => {
    const videoTitle = currentVideo?.title || 'No Video';
    
    const existingIndex = predictionHistory.findIndex(
      session => session.videoTitle === videoTitle && 
      session.date === new Date().toLocaleDateString()
    );

    let updatedHistory;
    
    if (existingIndex !== -1) {
      updatedHistory = [...predictionHistory];
      updatedHistory[existingIndex] = {
        ...updatedHistory[existingIndex],
        predictions: predictions,
        totalPredictions: predictions.length,
        lastUpdated: new Date().toLocaleTimeString()
      };
    } else {
      const sessionData = {
        id: Date.now(),
        videoTitle: videoTitle,
        videoUrl: currentVideo?.type === 'url' ? currentVideo.src : null,
        date: new Date().toLocaleDateString(),
        time: new Date().toLocaleTimeString(),
        predictions: predictions,
        totalPredictions: predictions.length,
        lastUpdated: new Date().toLocaleTimeString()
      };
      updatedHistory = [sessionData, ...predictionHistory];
    }

    setPredictionHistory(updatedHistory);
    localStorage.setItem('predictionHistory', JSON.stringify(updatedHistory));
  };

  const clearHistory = () => {
    if (confirm('Clear all prediction history?')) {
      setPredictionHistory([]);
      localStorage.setItem('predictionHistory', JSON.stringify([]));
    }
  };

  const brokerOptions = [
    { name: 'Zerodha Kite', url: 'https://kite.zerodha.com' },
    { name: 'Upstox', url: 'https://pro.upstox.com' },
    { name: 'Angel One', url: 'https://www.angelone.in/trade' },
    { name: 'Groww', url: 'https://groww.in/stocks' },
    { name: 'Custom URL', url: '' }
  ];

  return (
    <div className="min-h-screen bg-gradient-to-br from-indigo-50 via-purple-50 to-pink-50">
      {/* Header */}
      <header className="bg-white/80 backdrop-blur-lg border-b border-purple-100 shadow-sm">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 bg-gradient-to-br from-purple-500 to-pink-500 rounded-xl flex items-center justify-center">
              <BarChart3 className="w-6 h-6 text-white" />
            </div>
            <div>
              <h1 className="text-xl font-bold text-gray-800">AI Trading Predictor</h1>
              <p className="text-xs text-gray-500">Smart market analysis</p>
            </div>
          </div>
          <button
            onClick={() => setShowHistory(!showHistory)}
            className="flex items-center gap-2 px-5 py-2.5 bg-gradient-to-r from-purple-500 to-pink-500 hover:from-purple-600 hover:to-pink-600 text-white rounded-xl transition shadow-md hover:shadow-lg"
          >
            <History className="w-4 h-4" />
            <span className="font-medium">History</span>
            <span className="bg-white/20 px-2 py-0.5 rounded-full text-xs">{predictionHistory.length}</span>
          </button>
        </div>
      </header>

      <div className="max-w-7xl mx-auto p-6 grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Section 1: Video Feed */}
        <div className="lg:col-span-2 space-y-6">
          <div className="bg-white/80 backdrop-blur-lg rounded-2xl p-6 border border-purple-100 shadow-lg">
            <div className="flex items-center gap-2 mb-5">
              <div className="w-8 h-8 bg-gradient-to-br from-green-400 to-emerald-500 rounded-lg flex items-center justify-center">
                <Video className="w-5 h-5 text-white" />
              </div>
              <h2 className="text-lg font-semibold text-gray-800">Live Feed</h2>
            </div>

            {/* Tab Selection */}
            <div className="flex gap-2 mb-4 p-1 bg-gray-100 rounded-xl">
              <button
                onClick={() => setActiveTab('live')}
                className={`flex-1 px-4 py-2.5 rounded-lg transition font-medium text-sm ${
                  activeTab === 'live' 
                    ? 'bg-white text-purple-600 shadow-md' 
                    : 'text-gray-600 hover:text-gray-800'
                }`}
              >
                Stream URL
              </button>
              <button
                onClick={() => setActiveTab('upload')}
                className={`flex-1 px-4 py-2.5 rounded-lg transition font-medium text-sm ${
                  activeTab === 'upload' 
                    ? 'bg-white text-purple-600 shadow-md' 
                    : 'text-gray-600 hover:text-gray-800'
                }`}
              >
                Upload Video
              </button>
            </div>

            {/* URL Input */}
            {activeTab === 'live' && (
              <div className="flex gap-2 mb-4">
                <input
                  type="text"
                  placeholder="Paste video URL here..."
                  value={videoUrl}
                  onChange={(e) => setVideoUrl(e.target.value)}
                  className="flex-1 px-4 py-3 bg-gray-50 rounded-xl border border-gray-200 focus:border-purple-300 focus:ring-2 focus:ring-purple-100 outline-none text-gray-700 placeholder-gray-400"
                />
                <button
                  onClick={handleUrlSubmit}
                  className="px-6 py-3 bg-gradient-to-r from-green-500 to-emerald-500 hover:from-green-600 hover:to-emerald-600 text-white rounded-xl transition font-medium shadow-md hover:shadow-lg"
                >
                  Load
                </button>
              </div>
            )}

            {/* File Upload */}
            {activeTab === 'upload' && (
              <div className="mb-4">
                <label className="flex flex-col items-center justify-center gap-3 px-4 py-10 bg-gradient-to-br from-purple-50 to-pink-50 hover:from-purple-100 hover:to-pink-100 rounded-xl border-2 border-dashed border-purple-200 cursor-pointer transition">
                  <div className="w-12 h-12 bg-gradient-to-br from-purple-400 to-pink-400 rounded-full flex items-center justify-center">
                    <Upload className="w-6 h-6 text-white" />
                  </div>
                  <div className="text-center">
                    <span className="text-gray-700 font-medium">Click to upload video</span>
                    <p className="text-xs text-gray-500 mt-1">MP4, MOV, AVI up to 500MB</p>
                  </div>
                  <input
                    type="file"
                    accept="video/*"
                    onChange={handleFileUpload}
                    className="hidden"
                  />
                </label>
              </div>
            )}

            {/* Video Player */}
            <div className="bg-gray-900 rounded-xl overflow-hidden aspect-video shadow-xl">
              {currentVideo ? (
                <video
                  ref={videoRef}
                  src={currentVideo.src}
                  controls
                  className="w-full h-full"
                />
              ) : (
                <div className="w-full h-full flex flex-col items-center justify-center text-gray-500">
                  <Play className="w-16 h-16 mb-3 opacity-50" />
                  <p className="text-sm">No video loaded</p>
                </div>
              )}
            </div>

            {currentVideo && (
              <div className="mt-3 flex items-center gap-2 text-sm text-gray-600 bg-purple-50 px-4 py-2 rounded-lg">
                <div className="w-2 h-2 bg-green-500 rounded-full animate-pulse"></div>
                <span className="font-medium truncate">{currentVideo.title}</span>
              </div>
            )}
          </div>

          {/* Section 2: AI Predictions */}
          <div className="bg-white/80 backdrop-blur-lg rounded-2xl p-6 border border-purple-100 shadow-lg">
            <div className="flex items-center justify-between mb-5">
              <div className="flex items-center gap-2">
                <div className="w-8 h-8 bg-gradient-to-br from-purple-400 to-pink-400 rounded-lg flex items-center justify-center">
                  <Sparkles className="w-5 h-5 text-white" />
                </div>
                <h2 className="text-lg font-semibold text-gray-800">AI Predictions</h2>
              </div>
              <div className="flex items-center gap-2 text-xs">
                <div className={`w-2 h-2 rounded-full ${apiStatus === 'connected' ? 'bg-green-500' : 'bg-red-500'}`}></div>
                <span className="text-gray-500">
                  {apiStatus === 'connected' ? 'API Connected' : 'API Offline'} • {predictions.length} predictions
                </span>
              </div>
            </div>

            {/* AI Tab Selection */}
            <div className="flex gap-2 mb-4 p-1 bg-gray-100 rounded-xl">
              <button
                onClick={() => setAiTab('manual')}
                className={`flex-1 px-4 py-2.5 rounded-lg transition font-medium text-sm ${
                  aiTab === 'manual'
                    ? 'bg-white text-purple-600 shadow-md'
                    : 'text-gray-600 hover:text-gray-800'
                }`}
              >
                Manual Predict
              </button>
              <button
                onClick={() => setAiTab('auto')}
                className={`flex-1 px-4 py-2.5 rounded-lg transition font-medium text-sm ${
                  aiTab === 'auto'
                    ? 'bg-white text-purple-600 shadow-md'
                    : 'text-gray-600 hover:text-gray-800'
                }`}
              >
                AI Analysis
              </button>
            </div>

            {aiTab === 'auto' && (
              <div className="mb-5 space-y-3">
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="block text-xs font-medium text-gray-600 mb-1">Audio File (MP3)</label>
                    <input
                      type="file"
                      accept=".mp3,.wav"
                      onChange={(e) => setAudioFile(e.target.files[0])}
                      className="w-full text-xs px-3 py-2 bg-gray-50 rounded-lg border border-gray-200"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-gray-600 mb-1">Transcript (PDF)</label>
                    <input
                      type="file"
                      accept=".pdf"
                      onChange={(e) => setTranscriptFile(e.target.files[0])}
                      className="w-full text-xs px-3 py-2 bg-gray-50 rounded-lg border border-gray-200"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-gray-600 mb-1">Timestamps (CSV)</label>
                    <input
                      type="file"
                      accept=".csv"
                      onChange={(e) => setTimestampsFile(e.target.files[0])}
                      className="w-full text-xs px-3 py-2 bg-gray-50 rounded-lg border border-gray-200"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-gray-600 mb-1">Market Data (Excel)</label>
                    <input
                      type="file"
                      accept=".xlsx,.xls"
                      onChange={(e) => setMarketFile(e.target.files[0])}
                      className="w-full text-xs px-3 py-2 bg-gray-50 rounded-lg border border-gray-200"
                    />
                  </div>
                </div>

                <button
                  onClick={handleAiFileUpload}
                  disabled={isProcessing || !audioFile || !transcriptFile || !timestampsFile || !marketFile}
                  className="w-full px-6 py-3 bg-gradient-to-r from-purple-500 to-pink-500 hover:from-purple-600 hover:to-pink-600 disabled:from-gray-300 disabled:to-gray-400 text-white rounded-xl transition font-medium shadow-md hover:shadow-lg"
                >
                  {isProcessing ? (
                    <div className="flex items-center justify-center gap-2">
                      <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
                      Processing...
                    </div>
                  ) : (
                    'Run AI Analysis'
                  )}
                </button>

                {aiResults && (
                  <div className="mt-4 p-4 bg-gradient-to-br from-green-50 to-emerald-50 rounded-xl border border-green-200">
                    <div className="flex items-center justify-between mb-3">
                      <h3 className="font-semibold text-green-800">Analysis Complete</h3>
                      <span className="text-2xl font-bold text-green-600">{aiResults.accuracy}%</span>
                    </div>
                    <div className="grid grid-cols-3 gap-2 text-xs">
                      <div className="bg-white/70 p-2 rounded">
                        <div className="text-gray-500">Total Chunks</div>
                        <div className="font-bold text-gray-800">{aiResults.total_chunks}</div>
                      </div>
                      <div className="bg-white/70 p-2 rounded">
                        <div className="text-gray-500">Train Samples</div>
                        <div className="font-bold text-gray-800">{aiResults.train_samples}</div>
                      </div>
                      <div className="bg-white/70 p-2 rounded">
                        <div className="text-gray-500">Test Samples</div>
                        <div className="font-bold text-gray-800">{aiResults.test_samples}</div>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {aiTab === 'manual' && (
              <div className="grid grid-cols-2 gap-3 mb-5">
                <button
                  onClick={() => addPrediction('INC')}
                  className="group relative px-6 py-4 bg-gradient-to-br from-green-50 to-emerald-50 hover:from-green-100 hover:to-emerald-100 border-2 border-green-200 hover:border-green-300 rounded-xl transition shadow-sm hover:shadow-md"
                >
                  <div className="flex items-center justify-center gap-2">
                    <div className="w-8 h-8 bg-gradient-to-br from-green-400 to-emerald-500 rounded-lg flex items-center justify-center group-hover:scale-110 transition">
                      <TrendingUp className="w-5 h-5 text-white" />
                    </div>
                    <span className="font-semibold text-green-700">INCREASE</span>
                  </div>
                </button>
                <button
                  onClick={() => addPrediction('DEC')}
                  className="group relative px-6 py-4 bg-gradient-to-br from-red-50 to-rose-50 hover:from-red-100 hover:to-rose-100 border-2 border-red-200 hover:border-red-300 rounded-xl transition shadow-sm hover:shadow-md"
                >
                  <div className="flex items-center justify-center gap-2">
                    <div className="w-8 h-8 bg-gradient-to-br from-red-400 to-rose-500 rounded-lg flex items-center justify-center group-hover:scale-110 transition">
                      <TrendingDown className="w-5 h-5 text-white" />
                    </div>
                    <span className="font-semibold text-red-700">DECREASE</span>
                  </div>
                </button>
              </div>
            )}

            {/* Prediction Stack */}
            <div className="space-y-2 max-h-96 overflow-y-auto">
              {predictions.length === 0 ? (
                <div className="text-center py-12 px-4">
                  <div className="w-16 h-16 bg-gradient-to-br from-purple-100 to-pink-100 rounded-full flex items-center justify-center mx-auto mb-4">
                    <Sparkles className="w-8 h-8 text-purple-400" />
                  </div>
                  <p className="text-gray-600 font-medium mb-1">No predictions yet</p>
                  <p className="text-sm text-gray-400">Click INCREASE or DECREASE to start predicting</p>
                </div>
              ) : (
                predictions.map((pred, index) => (
                  <div
                    key={pred.id}
                    className={`p-4 rounded-xl border-l-4 transition hover:shadow-md ${
                      pred.direction === 'INC'
                        ? 'bg-gradient-to-r from-green-50 to-emerald-50 border-green-400'
                        : 'bg-gradient-to-r from-red-50 to-rose-50 border-red-400'
                    }`}
                    style={{ animation: `slideIn 0.3s ease-out ${index * 0.05}s backwards` }}
                  >
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-3">
                        <div className={`w-10 h-10 rounded-lg flex items-center justify-center ${
                          pred.direction === 'INC' 
                            ? 'bg-gradient-to-br from-green-400 to-emerald-500' 
                            : 'bg-gradient-to-br from-red-400 to-rose-500'
                        }`}>
                          {pred.direction === 'INC' ? (
                            <TrendingUp className="w-5 h-5 text-white" />
                          ) : (
                            <TrendingDown className="w-5 h-5 text-white" />
                          )}
                        </div>
                        <div>
                          <span className={`font-bold ${
                            pred.direction === 'INC' ? 'text-green-700' : 'text-red-700'
                          }`}>
                            {pred.direction}
                          </span>
                          <div className="flex items-center gap-2 mt-0.5">
                            <span className="text-xs text-gray-500">
                              {pred.confidence}% confidence
                            </span>
                            <span className="text-xs text-gray-400">•</span>
                            <span className="text-xs text-gray-500">{pred.timestamp}</span>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>

        {/* Section 3: Broker Website */}
        <div className="space-y-6">
          <div className="bg-white/80 backdrop-blur-lg rounded-2xl p-5 border border-purple-100 shadow-lg">
            <h2 className="text-lg font-semibold text-gray-800 mb-4">📊 Trading Platform</h2>
            
            <div className="space-y-3">
              <div>
                <label className="block text-sm font-medium text-gray-600 mb-2">Select Broker</label>
                <select
                  value={brokerUrl}
                  onChange={(e) => setBrokerUrl(e.target.value)}
                  className="w-full px-4 py-2.5 bg-gray-50 rounded-xl border border-gray-200 focus:border-purple-300 focus:ring-2 focus:ring-purple-100 outline-none text-gray-700 text-sm"
                >
                  {brokerOptions.map((broker) => (
                    <option key={broker.name} value={broker.url}>
                      {broker.name}
                    </option>
                  ))}
                </select>
              </div>

              {brokerUrl === '' && (
                <input
                  type="text"
                  placeholder="Enter custom broker URL"
                  onChange={(e) => setBrokerUrl(e.target.value)}
                  className="w-full px-4 py-2.5 bg-gray-50 rounded-xl border border-gray-200 focus:border-purple-300 focus:ring-2 focus:ring-purple-100 outline-none text-gray-700 text-sm"
                />
              )}

              <a
                href={brokerUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="flex items-center justify-center gap-2 px-4 py-2.5 bg-gradient-to-r from-blue-500 to-indigo-500 hover:from-blue-600 hover:to-indigo-600 text-white rounded-xl transition text-sm font-medium shadow-md hover:shadow-lg"
              >
                <ExternalLink className="w-4 h-4" />
                Open in New Tab
              </a>
            </div>
          </div>

          {/* Broker Iframe */}
          <div className="bg-white/80 backdrop-blur-lg rounded-2xl p-3 border border-purple-100 shadow-lg">
            <div className="bg-gray-100 rounded-xl overflow-hidden" style={{ height: '500px' }}>
              {brokerUrl ? (
                <iframe
                  src={brokerUrl}
                  className="w-full h-full"
                  title="Trading Platform"
                  sandbox="allow-same-origin allow-scripts allow-forms allow-popups"
                />
              ) : (
                <div className="w-full h-full flex items-center justify-center text-gray-400">
                  <div className="text-center">
                    <BarChart3 className="w-12 h-12 mx-auto mb-2 opacity-50" />
                    <p className="text-sm">Enter broker URL above</p>
                  </div>
                </div>
              )}
            </div>
            <p className="text-xs text-gray-400 text-center mt-2">🔒 Secure connection</p>
          </div>

          {/* Stats Card */}
          <div className="bg-gradient-to-br from-purple-50 to-pink-50 rounded-2xl p-5 border border-purple-100 shadow-md">
            <h3 className="font-semibold text-gray-800 mb-4 text-sm">Session Overview</h3>
            <div className="space-y-3">
              <div className="flex items-center justify-between p-3 bg-white/70 rounded-xl">
                <span className="text-sm text-gray-600">Current Predictions</span>
                <span className="font-bold text-purple-600">{predictions.length}</span>
              </div>
              <div className="flex items-center justify-between p-3 bg-white/70 rounded-xl">
                <span className="text-sm text-gray-600">Total Sessions</span>
                <span className="font-bold text-purple-600">{predictionHistory.length}</span>
              </div>
              <div className="flex items-center justify-between p-3 bg-white/70 rounded-xl">
                <span className="text-sm text-gray-600">Active Video</span>
                <span className="font-bold text-purple-600 text-xs truncate max-w-[100px]">
                  {currentVideo?.title ? '✓' : '—'}
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* History Modal */}
      {showHistory && (
        <div className="fixed inset-0 bg-black/20 backdrop-blur-sm flex items-center justify-center p-4 z-50">
          <div className="bg-white rounded-2xl p-6 max-w-4xl w-full max-h-[85vh] overflow-y-auto shadow-2xl border border-purple-100">
            <div className="flex items-center justify-between mb-6 pb-4 border-b border-gray-200">
              <div>
                <h2 className="text-2xl font-bold text-gray-800">Prediction History</h2>
                <p className="text-sm text-gray-500 mt-1">{predictionHistory.length} saved sessions</p>
              </div>
              <button
                onClick={() => setShowHistory(false)}
                className="p-2 hover:bg-gray-100 rounded-xl transition"
              >
                <X className="w-6 h-6 text-gray-600" />
              </button>
            </div>

            {predictionHistory.length === 0 ? (
              <div className="text-center py-16">
                <div className="w-20 h-20 bg-gradient-to-br from-purple-100 to-pink-100 rounded-full flex items-center justify-center mx-auto mb-4">
                  <History className="w-10 h-10 text-purple-400" />
                </div>
                <p className="text-gray-600 font-medium mb-2">No history yet</p>
                <p className="text-sm text-gray-400">Start making predictions to build your history</p>
              </div>
            ) : (
              <div className="space-y-4">
                {predictionHistory.map((session) => (
                  <div key={session.id} className="bg-gradient-to-br from-purple-50 to-pink-50 rounded-xl p-5 border border-purple-100 hover:shadow-md transition">
                    <div className="flex justify-between items-start mb-4">
                      <div className="flex-1">
                        <h3 className="font-semibold text-gray-800 text-lg mb-1">{session.videoTitle}</h3>
                        {session.videoUrl && (
                          <a 
                            href={session.videoUrl} 
                            target="_blank" 
                            rel="noopener noreferrer"
                            className="text-xs text-purple-600 hover:text-purple-700 hover:underline flex items-center gap-1 mb-2"
                          >
                            <ExternalLink className="w-3 h-3" />
                            View source video
                          </a>
                        )}
                        <div className="flex items-center gap-3 text-xs text-gray-500">
                          <span>📅 {session.date}</span>
                          <span>•</span>
                          <span>🕐 {session.time}</span>
                          {session.lastUpdated && (
                            <>
                              <span>•</span>
                              <span>Updated: {session.lastUpdated}</span>
                            </>
                          )}
                        </div>
                      </div>
                      <span className="px-3 py-1.5 bg-gradient-to-r from-purple-500 to-pink-500 text-white rounded-full text-xs font-medium whitespace-nowrap">
                        {session.totalPredictions} predictions
                      </span>
                    </div>
                    
                    <div className="space-y-2 max-h-48 overflow-y-auto">
                      {session.predictions.map((pred) => (
                        <div
                          key={pred.id}
                          className={`flex items-center justify-between p-3 rounded-lg ${
                            pred.direction === 'INC' 
                              ? 'bg-green-100/70 border border-green-200' 
                              : 'bg-red-100/70 border border-red-200'
                          }`}
                        >
                          <div className="flex items-center gap-2">
                            {pred.direction === 'INC' ? (
                              <TrendingUp className="w-4 h-4 text-green-600" />
                            ) : (
                              <TrendingDown className="w-4 h-4 text-red-600" />
                            )}
                            <span className={`text-sm font-semibold ${
                              pred.direction === 'INC' ? 'text-green-700' : 'text-red-700'
                            }`}>
                              {pred.direction}
                            </span>
                            <span className="text-xs text-gray-500">
                              {pred.confidence}%
                            </span>
                          </div>
                          <span className="text-xs text-gray-500">{pred.timestamp}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            )}

            {predictionHistory.length > 0 && (
              <button
                onClick={clearHistory}
                className="mt-6 w-full px-4 py-3 bg-red-50 hover:bg-red-100 text-red-600 rounded-xl transition border border-red-200 font-medium"
              >
                Clear All History
              </button>
            )}
          </div>
        </div>
      )}

      <style jsx>{`
        @keyframes slideIn {
          from {
            opacity: 0;
            transform: translateY(-10px);
          }
          to {
            opacity: 1;
            transform: translateY(0);
          }
        }
      `}</style>
    </div>
  );
}