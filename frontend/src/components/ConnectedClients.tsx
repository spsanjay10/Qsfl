import { useState } from 'react'
import { motion } from 'framer-motion'
import {
  UsersIcon,
  PlusIcon,
  MapPinIcon,
  ShieldCheckIcon,
  ExclamationTriangleIcon,
  ComputerDesktopIcon,
  TrashIcon,
  LockClosedIcon,
  LockOpenIcon,
} from '@heroicons/react/24/outline'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import toast from 'react-hot-toast'

import AddClientModal from '@/components/clients/AddClientModal'
import ClientDetailsModal from '@/components/clients/ClientDetailsModal'
import { deleteClient, toggleClientQuarantine } from '@/api/clients'
import { cn } from '@/utils/cn'

interface ConnectedClientsProps {
  data: any
}

export default function ConnectedClients({ data }: ConnectedClientsProps) {
  const [isAddModalOpen, setIsAddModalOpen] = useState(false)
  const [selectedClient, setSelectedClient] = useState<any>(null)
  const [isDetailsModalOpen, setIsDetailsModalOpen] = useState(false)

  const queryClient = useQueryClient()

  const deleteClientMutation = useMutation({
    mutationFn: deleteClient,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['dashboard'] })
      toast.success('Client deleted successfully')
    },
    onError: (error: any) => {
      toast.error(error.message || 'Failed to delete client')
    },
  })

  const quarantineMutation = useMutation({
    mutationFn: toggleClientQuarantine,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['dashboard'] })
      toast.success('Client status updated')
    },
    onError: (error: any) => {
      toast.error(error.message || 'Failed to update client')
    },
  })

  const clients = data?.clients || {}
  const clientEntries = Object.entries(clients)

  const getTypeConfig = (type: string) => {
    const configs = {
      honest: {
        color: 'text-green-600 dark:text-green-400',
        bgColor: 'bg-green-100 dark:bg-green-900/20',
        borderColor: 'border-green-200 dark:border-green-700',
        icon: ShieldCheckIcon,
        label: 'Honest',
      },
      suspicious: {
        color: 'text-yellow-600 dark:text-yellow-400',
        bgColor: 'bg-yellow-100 dark:bg-yellow-900/20',
        borderColor: 'border-yellow-200 dark:border-yellow-700',
        icon: ExclamationTriangleIcon,
        label: 'Suspicious',
      },
      malicious: {
        color: 'text-red-600 dark:text-red-400',
        bgColor: 'bg-red-100 dark:bg-red-900/20',
        borderColor: 'border-red-200 dark:border-red-700',
        icon: ExclamationTriangleIcon,
        label: 'Malicious',
      },
    }
    return configs[type as keyof typeof configs] || configs.honest
  }

  const handleClientClick = (clientId: string, client: any) => {
    setSelectedClient({ id: clientId, ...client })
    setIsDetailsModalOpen(true)
  }

  const handleDeleteClient = (clientId: string, e: React.MouseEvent) => {
    e.stopPropagation()
    if (confirm(`Are you sure you want to delete client "${clientId}"?`)) {
      deleteClientMutation.mutate(clientId)
    }
  }

  const handleToggleQuarantine = (clientId: string, e: React.MouseEvent) => {
    e.stopPropagation()
    quarantineMutation.mutate(clientId)
  }

  return (
    <>
      <div
        className="rounded-2xl p-6"
        style={{
          background: 'rgba(255,255,255,0.03)',
          border: '1px solid rgba(255,255,255,0.07)',
        }}
      >
        <div className="flex items-center justify-between mb-6">
          <h3 className="text-base font-semibold text-slate-200 flex items-center gap-2">
            <UsersIcon className="h-5 w-5 text-cyber-400" />
            Connected Clients ({clientEntries.length})
          </h3>
          <button
            onClick={() => setIsAddModalOpen(true)}
            className="flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-semibold text-white transition-all duration-200 hover:scale-105"
            style={{
              background: 'linear-gradient(135deg, #0891b2, #7c3aed)',
              boxShadow: '0 0 15px rgba(6,182,212,0.25)',
            }}
          >
            <PlusIcon className="h-4 w-4" />
            <span>Add Client</span>
          </button>
        </div>

        {clientEntries.length === 0 ? (
          <div className="text-center py-12">
            <UsersIcon className="h-16 w-16 text-gray-400 mx-auto mb-4" />
            <h4 className="text-lg font-medium text-gray-900 dark:text-white mb-2">No Clients Connected</h4>
            <p className="text-gray-500 dark:text-gray-400 mb-6">
              Add your first client to start monitoring the federated learning network.
            </p>
            <button
              onClick={() => setIsAddModalOpen(true)}
              className="inline-flex items-center space-x-2 px-6 py-3 bg-gradient-to-r from-primary-600 to-secondary-600 text-white rounded-lg hover:from-primary-700 hover:to-secondary-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-primary-500 transition-all duration-200"
            >
              <PlusIcon className="h-5 w-5" />
              <span>Add First Client</span>
            </button>
          </div>
        ) : (
          <div className="max-h-96 overflow-y-auto scrollbar-thin space-y-2 pr-1">
            {clientEntries.map(([clientId, client]: [string, any]) => {
              const typeConfig = getTypeConfig(client.type)
              const TypeIcon = typeConfig.icon

              return (
                <motion.div
                  key={clientId}
                  initial={{ opacity: 0, x: -10 }}
                  animate={{ opacity: 1, x: 0 }}
                  className="flex items-center gap-3 px-4 py-3 rounded-xl cursor-pointer transition-all duration-200"
                  style={{ background: 'rgba(255,255,255,0.04)', border: '1px solid rgba(255,255,255,0.07)' }}
                  whileHover={{ x: 3, background: 'rgba(255,255,255,0.07)' } as any}
                  onClick={() => handleClientClick(clientId, client)}
                >
                  {/* Status dot */}
                  <div className={`w-2 h-2 rounded-full flex-shrink-0 ${client.quarantined ? 'bg-red-500' :
                      client.status === 'active' ? 'bg-green-500' : 'bg-slate-500'
                    }`} />

                  {/* Icon */}
                  <div className={`p-1.5 rounded-lg flex-shrink-0 ${typeConfig.bgColor}`}>
                    <TypeIcon className={`h-3.5 w-3.5 ${typeConfig.color}`} />
                  </div>

                  {/* Name + location */}
                  <div className="flex-1 min-w-0">
                    <p className="text-sm font-medium text-slate-200 truncate">{clientId}</p>
                    <p className="text-xs text-slate-500 truncate">
                      {client.location ? `${client.location.city}, ${client.location.country}` : 'Unknown'}
                    </p>
                  </div>

                  {/* Type badge */}
                  <span
                    className="flex-shrink-0 text-xs font-semibold px-2.5 py-1 rounded-full"
                    style={{
                      background: `${typeConfig.color.includes('green') ? 'rgba(34,197,94,0.12)' : typeConfig.color.includes('red') ? 'rgba(239,68,68,0.12)' : 'rgba(245,158,11,0.12)'}`,
                      color: typeConfig.color.includes('green') ? '#4ade80' : typeConfig.color.includes('red') ? '#f87171' : '#fbbf24',
                      border: `1px solid ${typeConfig.color.includes('green') ? 'rgba(34,197,94,0.3)' : typeConfig.color.includes('red') ? 'rgba(239,68,68,0.3)' : 'rgba(245,158,11,0.3)'}`,
                    }}
                  >
                    {typeConfig.label}
                  </span>

                  {/* Action buttons */}
                  <div className="flex gap-1 flex-shrink-0" onClick={e => e.stopPropagation()}>
                    <button
                      onClick={(e) => handleToggleQuarantine(clientId, e)}
                      className="p-1.5 rounded-lg text-slate-500 hover:text-yellow-400 hover:bg-yellow-400/10 transition-all"
                      title={client.quarantined ? 'Unquarantine' : 'Quarantine'}
                    >
                      {client.quarantined ? (
                        <LockOpenIcon className="h-3.5 w-3.5" />
                      ) : (
                        <LockClosedIcon className="h-3.5 w-3.5" />
                      )}
                    </button>
                    <button
                      onClick={(e) => handleDeleteClient(clientId, e)}
                      className="p-1.5 rounded-lg text-slate-500 hover:text-red-400 hover:bg-red-400/10 transition-all"
                      title="Delete Client"
                    >
                      <TrashIcon className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </motion.div>
              )
            })}
          </div>
        )}
      </div>

      {/* Add Client Modal */}
      <AddClientModal
        isOpen={isAddModalOpen}
        onClose={() => setIsAddModalOpen(false)}
      />

      {/* Client Details Modal */}
      <ClientDetailsModal
        client={selectedClient}
        isOpen={isDetailsModalOpen}
        onClose={() => {
          setIsDetailsModalOpen(false)
          setSelectedClient(null)
        }}
      />
    </>
  )
}