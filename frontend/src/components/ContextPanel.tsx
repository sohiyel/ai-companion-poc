import React from 'react';
import { Database, MessageCircle, Clock, TrendingUp } from 'lucide-react';
import type { RetrievedContext } from '../services/types';

interface ContextPanelProps {
  context: RetrievedContext | null;
}

export const ContextPanel: React.FC<ContextPanelProps> = ({ context }) => {
  if (!context) {
    return (
      <div className="h-full flex flex-col bg-white">
        <div className="bg-gray-50 px-4 py-3 border-b flex-shrink-0">
          <h2 className="text-lg font-semibold text-gray-800">Retrieved Context</h2>
          <p className="text-sm text-gray-600">
            Debug view of context provided to agents
          </p>
        </div>
        <div className="flex-1 flex items-center justify-center text-gray-400">
          <div className="text-center">
            <Database className="h-12 w-12 mx-auto mb-2 opacity-50" />
            <p className="text-sm">No context retrieved yet</p>
            <p className="text-xs mt-1">Send a message to see retrieved context</p>
          </div>
        </div>
      </div>
    );
  }

  const {
    facts = [],
    short_term_messages = [],
    long_term_messages = [],
    fact_count = 0,
    short_term_count = 0,
    long_term_count = 0,
    total_context_items = 0,
    retrieval_time_ms = 0,
  } = context;

  return (
    <div className="h-full flex flex-col bg-white overflow-hidden break-words">
      {/* Header */}
      <div className="bg-gray-50 px-4 py-3 border-b flex-shrink-0">
        <h2 className="text-lg font-semibold text-gray-800">Retrieved Context</h2>
        <div className="flex items-center mt-1 text-xs text-gray-600">
          <span>{total_context_items} items</span>
          <span className="mx-1">•</span>
          <span>{retrieval_time_ms.toFixed(0)}ms</span>
        </div>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto overflow-x-hidden p-4 space-y-4">
        {/* Facts Section */}
        {fact_count > 0 && (
          <div className="border rounded-lg p-3 min-w-0 w-full">
            <div className="flex items-center mb-2">
              <Database className="h-4 w-4 text-purple-600 mr-2" />
              <h3 className="text-sm font-semibold text-gray-800">
                Facts ({fact_count})
              </h3>
            </div>
            <div className="space-y-2">
              {facts.slice(0, 5).map((fact, index) => (
                <div key={index} className="text-xs bg-purple-50 p-2 rounded max-w-full">
                  <div className="flex items-center justify-between mb-1 min-w-0">
                    <span className="font-medium text-purple-900">{fact.key}</span>
                    <div className="flex items-center space-x-2">
                      {fact.relevance !== undefined && (
                        <span className="text-blue-600" title="Relevance to current message">
                          R:{(fact.relevance * 100).toFixed(0)}%
                        </span>
                      )}
                      <span className="text-purple-600" title="Confidence score">
                        C:{(fact.confidence * 100).toFixed(0)}%
                      </span>
                    </div>
                  </div>
                  <p className="text-gray-700 break-words whitespace-normal">{fact.value}</p>
                  <p className="text-gray-500 mt-1 break-words whitespace-normal">{fact.type}</p>
                </div>
              ))}
              {fact_count > 5 && (
                <p className="text-xs text-gray-500 text-center">
                  +{fact_count - 5} more facts
                </p>
              )}
            </div>
          </div>
        )}

        {/* Short-term Memory Section */}
        {short_term_count > 0 && (
          <div className="border rounded-lg p-3 min-w-0 w-full">
            <div className="flex items-center mb-2">
              <Clock className="h-4 w-4 text-blue-600 mr-2" />
              <h3 className="text-sm font-semibold text-gray-800">
                Short-term Memory ({short_term_count})
              </h3>
            </div>
            <div className="space-y-2">
              {short_term_messages.slice(0, 3).map((msg, index) => (
                <div key={index} className="text-xs bg-blue-50 p-2 rounded max-w-full">
                  <div className="font-medium text-blue-900 mb-1">{msg.role}</div>
                  <p className="text-gray-700 break-words whitespace-normal line-clamp-3">{msg.content}</p>
                </div>
              ))}
              {short_term_count > 3 && (
                <p className="text-xs text-gray-500 text-center">
                  +{short_term_count - 3} more messages
                </p>
              )}
            </div>
          </div>
        )}

        {/* Long-term Memory Section */}
        {long_term_count > 0 && (
          <div className="border rounded-lg p-3 min-w-0 w-full">
            <div className="flex items-center mb-2">
              <TrendingUp className="h-4 w-4 text-green-600 mr-2" />
              <h3 className="text-sm font-semibold text-gray-800">
                Long-term Memory ({long_term_count})
              </h3>
            </div>
            <div className="space-y-2">
              {long_term_messages.slice(0, 3).map((msg, index) => (
                <div key={index} className="text-xs bg-green-50 p-2 rounded max-w-full">
                  <div className="flex items-center justify-between mb-1 min-w-0">
                    <span className="font-medium text-green-900">{msg.role}</span>
                    <span className="text-green-600">
                      {((msg.similarity || 0) * 100).toFixed(0)}%
                    </span>
                  </div>
                  <p className="text-gray-700 break-words whitespace-normal line-clamp-3">{msg.content}</p>
                </div>
              ))}
              {long_term_count > 3 && (
                <p className="text-xs text-gray-500 text-center">
                  +{long_term_count - 3} more messages
                </p>
              )}
            </div>
          </div>
        )}

        {total_context_items === 0 && (
          <div className="text-center text-gray-400 mt-8">
            <MessageCircle className="h-12 w-12 mx-auto mb-2 opacity-50" />
            <p className="text-sm">No context items retrieved</p>
          </div>
        )}
      </div>
    </div>
  );
};
