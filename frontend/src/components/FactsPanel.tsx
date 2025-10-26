import React, { useState } from 'react';
import { RefreshCw, Info } from 'lucide-react';
import { apiService } from '../services/api';
import type { UserFact } from '../services/types';

interface FactsPanelProps {
  userId: string;
  retrievedContext?: any;
}

export const FactsPanel: React.FC<FactsPanelProps> = ({ userId, retrievedContext }) => {
  const [facts, setFacts] = useState<UserFact[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [minConfidence, setMinConfidence] = useState(0.3);
  const [showAllFacts, setShowAllFacts] = useState(false);

  // Update facts when retrievedContext changes
  React.useEffect(() => {
    if (retrievedContext?.facts && !showAllFacts) {
      // Convert retrieved context facts to UserFact format
      const contextFacts: UserFact[] = retrievedContext.facts.map((fact: any) => ({
        key: fact.key,
        value: fact.value,
        confidence: fact.confidence,
        type: fact.type,
        category: fact.category || 'unknown',
        extraction_count: 1,
        last_updated: new Date().toISOString(),
      }));
      setFacts(contextFacts);
    }
  }, [retrievedContext, showAllFacts]);

  const fetchFacts = async () => {
    if (!userId.trim()) {
      setError('Please enter a user ID');
      return;
    }

    setIsLoading(true);
    setError(null);

    try {
      const response = await apiService.getUserFacts(userId, minConfidence);
      setFacts(response.facts);
      setShowAllFacts(true);
    } catch (err) {
      console.error('Error fetching facts:', err);
      setError('Failed to fetch facts. Please try again.');
    } finally {
      setIsLoading(false);
    }
  };

  const getConfidenceColor = (confidence: number) => {
    if (confidence >= 0.8) return 'text-green-600 bg-green-100';
    if (confidence >= 0.6) return 'text-yellow-600 bg-yellow-100';
    return 'text-red-600 bg-red-100';
  };

  const formatConfidence = (confidence: number) => {
    return `${Math.round(confidence * 100)}%`;
  };

  const handleShowRetrievedFacts = () => {
    setShowAllFacts(false);
    if (retrievedContext?.facts) {
      const contextFacts: UserFact[] = retrievedContext.facts.map((fact: any) => ({
        key: fact.key,
        value: fact.value,
        confidence: fact.confidence,
        type: fact.type,
        category: fact.category || 'unknown',
        extraction_count: 1,
        last_updated: new Date().toISOString(),
      }));
      setFacts(contextFacts);
    } else {
      setFacts([]);
    }
  };

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="p-4 border-b bg-gray-50 flex-shrink-0">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-lg font-semibold text-gray-800">
            {showAllFacts ? 'All Facts' : 'Retrieved Facts'}
          </h2>
          <div className="flex items-center space-x-2">
            {showAllFacts && (
              <button
                onClick={handleShowRetrievedFacts}
                className="px-3 py-1 bg-gray-600 text-white rounded-md hover:bg-gray-700 focus:outline-none focus:ring-2 focus:ring-gray-500 focus:ring-offset-2 text-sm"
              >
                Show Retrieved
              </button>
            )}
            <button
              onClick={fetchFacts}
              disabled={isLoading}
              className="px-3 py-1 bg-blue-600 text-white rounded-md hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2 disabled:opacity-50 disabled:cursor-not-allowed text-sm flex items-center space-x-1"
            >
              <RefreshCw className={`h-4 w-4 ${isLoading ? 'animate-spin' : ''}`} />
              <span>{isLoading ? 'Loading...' : showAllFacts ? 'Refresh' : 'Show All'}</span>
            </button>
          </div>
        </div>

        {/* Confidence Filter */}
        <div className="flex items-center space-x-2 text-sm">
          <label htmlFor="confidence" className="text-gray-600">
            Min confidence:
          </label>
          <select
            id="confidence"
            value={minConfidence}
            onChange={(e) => setMinConfidence(parseFloat(e.target.value))}
            className="px-2 py-1 border border-gray-300 rounded text-sm focus:outline-none focus:ring-1 focus:ring-blue-500"
          >
            <option value={0.1}>10%</option>
            <option value={0.3}>30%</option>
            <option value={0.5}>50%</option>
            <option value={0.7}>70%</option>
            <option value={0.9}>90%</option>
          </select>
        </div>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto p-4">
        {error && (
          <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded mb-4">
            <div className="flex items-center">
              <Info className="h-4 w-4 mr-2" />
              {error}
            </div>
          </div>
        )}

        {facts.length === 0 && !error && !isLoading && (
          <div className="text-center text-gray-500 mt-8">
            <Info className="h-8 w-8 mx-auto mb-3 opacity-50" />
            {showAllFacts ? (
              <>
                <p>No facts found</p>
                <p className="text-sm mt-2">Click "Show Retrieved" to see context facts</p>
              </>
            ) : (
              <>
                <p>No facts retrieved in context</p>
                <p className="text-sm mt-2">Send a message to see retrieved facts or click "Show All" to see all facts</p>
              </>
            )}
          </div>
        )}

        {facts.length > 0 && (
          <div className="space-y-3">
            <div className="text-sm text-gray-600 mb-4">
              <strong>Total facts:</strong> {facts.length}
            </div>

            {facts.map((fact, index) => (
              <div key={index} className="bg-white border border-gray-200 rounded-lg p-3 hover:shadow-sm transition-shadow">
                <div className="flex items-start justify-between mb-2">
                  <div className="flex-1">
                    <h3 className="font-medium text-gray-800 text-sm">
                      {fact.key}
                    </h3>
                    <p className="text-gray-600 text-sm mt-1">
                      {fact.value}
                    </p>
                  </div>
                  <span className={`px-2 py-1 rounded text-xs font-medium ${getConfidenceColor(fact.confidence)}`}>
                    {formatConfidence(fact.confidence)}
                  </span>
                </div>

                <div className="flex justify-between items-center text-xs text-gray-500">
                  <div className="flex space-x-4">
                    <span>
                      <strong>Type:</strong> {fact.type}
                    </span>
                    <span>
                      <strong>Category:</strong> {fact.category}
                    </span>
                  </div>
                  <div className="flex space-x-4">
                    <span>
                      <strong>Count:</strong> {fact.extraction_count}
                    </span>
                  </div>
                </div>

                <div className="text-xs text-gray-400 mt-1">
                  <strong>Last updated:</strong> {new Date(fact.last_updated).toLocaleString()}
                </div>
              </div>
            ))}
          </div>
        )}

        {isLoading && (
          <div className="flex justify-center items-center py-8">
            <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600"></div>
            <span className="ml-2 text-gray-600">Loading facts...</span>
          </div>
        )}
      </div>
    </div>
  );
};