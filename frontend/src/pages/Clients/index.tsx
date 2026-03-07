import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import {
  MagnifyingGlassIcon,
  UserPlusIcon,
  ShieldCheckIcon,
  ExclamationTriangleIcon,
} from '@heroicons/react/24/outline'
import toast from 'react-hot-toast'

import PageHeader from '@/components/ui/PageHeader'
import ClientCard from '@/components/clients/ClientCard'
import AddClientModal from '@/components/clients/AddClientModal'
import ClientDetailsModal from '@/components/clients/ClientDetailsModal'
import ConfirmDialog from '@/components/ui/ConfirmDialog'
import { useSocket } from '@/hooks/useSocket'
import { getClients, deleteClient } from '@/api/clients'

const CLIENT_TYPES = [
  { value: 'all', label: 'All Clients', color: 'gray' },
  { value: 'honest', label: 'Honest', color: 'green' },
  { value: 'suspicious', label: 'Suspicious', color: 'yellow' },
  { value: 'malicious', label: 'Malicious', color: 'red' },
]

const CLIENT_STATUS = [
  { value: 'all', label: 'All Status' },
  { value: 'active', label: 'Active' },
  { value: 'quarantined', label: 'Quarantined' },
  { value: 'offline', label: 'Offline' },
]

export default function Clients() {
  const [searchTerm, setSearchTerm] = useState('')
  const [selectedType, setSelectedType] = useState('all')
  const [selectedStatus, setSelectedStatus] = useState('all')
  const [isAddModalOpen, setIsAddModalOpen] = useState(false)
  const [selectedClient, setSelectedClient] = useState<any>(null)
  const [clientToDelete, setClientToDelete] = useState<any>(null)

  const queryClient = useQueryClient()

  // Fetch clients data
  const { data: clientsData, isLoading } = useQuery({
    queryKey: ['clients'],
    queryFn: getClients,
    refetchInterval: 5000,
  })

  // Real-time updates
  const { data: realtimeData } = useSocket('dashboard_update')
  const clients = realtimeData?.clients || clientsData?.clients || {}

  // Delete client mutation
  const deleteClientMutation = useMutation({
    mutationFn: deleteClient,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['clients'] })
      toast.success('Client deleted successfully')
      setClientToDelete(null)
    },
    onError: () => {
      toast.error('Failed to delete client')
    },
  })

  // Filter clients
  const filteredClients = Object.entries(clients).filter(([clientId, client]: [string, any]) => {
    const matchesSearch = clientId.toLowerCase().includes(searchTerm.toLowerCase()) ||
      client.location?.city?.toLowerCase().includes(searchTerm.toLowerCase())
    const matchesType = selectedType === 'all' || client.type === selectedType
    const matchesStatus = selectedStatus === 'all' ||
      (selectedStatus === 'quarantined' && client.quarantined) ||
      (selectedStatus === 'active' && !client.quarantined && client.status === 'active') ||
      (selectedStatus === 'offline' && client.status === 'offline')

    return matchesSearch && matchesType && matchesStatus
  })

  // Statistics
  const stats = {
    total: Object.keys(clients).length,
    honest: Object.values(clients).filter((c: any) => c.type === 'honest').length,
    suspicious: Object.values(clients).filter((c: any) => c.type === 'suspicious').length,
    malicious: Object.values(clients).filter((c: any) => c.type === 'malicious').length,
    quarantined: Object.values(clients).filter((c: any) => c.quarantined).length,
    active: Object.values(clients).filter((c: any) => c.status === 'active' && !c.quarantined).length,
  }

  const handleDeleteClient = (client: any) => {
    setClientToDelete(client)
  }

  const confirmDelete = () => {
    if (clientToDelete) {
      deleteClientMutation.mutate(clientToDelete.id)
    }
  }

  if (isLoading) {
    return (
      <div className="space-y-6">
        <div className="animate-pulse">
          <div className="h-8 bg-gray-200 dark:bg-gray-700 rounded w-1/4 mb-6"></div>
          <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
            {[...Array(8)].map((_, i) => (
              <div key={i} className="bg-white dark:bg-gray-800 rounded-lg p-6 h-48"></div>
            ))}
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <PageHeader
        title="Client Management"
        description="Monitor and manage federated learning clients"
      >
        <div className="flex items-center space-x-3">
          <button
            onClick={() => setIsAddModalOpen(true)}
            className="btn-primary flex items-center space-x-2"
          >
            <UserPlusIcon className="h-5 w-5" />
            <span>Add Client</span>
          </button>
        </div>
      </PageHeader>

      {/* Statistics Cards */}
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
        {[
          { label: 'Total', value: stats.total, color: '#22d3ee', icon: UserPlusIcon, bg: 'rgba(6,182,212,0.08)', border: 'rgba(6,182,212,0.2)' },
          { label: 'Honest', value: stats.honest, color: '#4ade80', icon: ShieldCheckIcon, bg: 'rgba(34,197,94,0.08)', border: 'rgba(34,197,94,0.2)' },
          { label: 'Suspicious', value: stats.suspicious, color: '#fbbf24', icon: ExclamationTriangleIcon, bg: 'rgba(245,158,11,0.08)', border: 'rgba(245,158,11,0.2)' },
          { label: 'Malicious', value: stats.malicious, color: '#f87171', icon: ExclamationTriangleIcon, bg: 'rgba(239,68,68,0.08)', border: 'rgba(239,68,68,0.2)' },
          { label: 'Quarantined', value: stats.quarantined, color: '#fb923c', icon: ExclamationTriangleIcon, bg: 'rgba(249,115,22,0.08)', border: 'rgba(249,115,22,0.2)' },
          { label: 'Active', value: stats.active, color: '#a78bfa', icon: UserPlusIcon, bg: 'rgba(167,139,250,0.08)', border: 'rgba(167,139,250,0.2)' },
        ].map((stat, i) => (
          <motion.div
            key={stat.label}
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.06 }}
            whileHover={{ y: -2 }}
            className="relative rounded-2xl p-4 overflow-hidden"
            style={{ background: stat.bg, border: `1px solid ${stat.border}` }}
          >
            <div className="absolute top-0 left-0 right-0 h-px"
              style={{ background: `linear-gradient(90deg, transparent, ${stat.color}60, transparent)` }} />
            <div className="p-2 rounded-xl w-fit mb-2" style={{ background: `${stat.color}18` }}>
              <stat.icon className="h-4 w-4" style={{ color: stat.color }} />
            </div>
            <p className="text-lg font-bold text-slate-100">{stat.value}</p>
            <p className="text-[10px] text-slate-500 mt-0.5 font-medium uppercase tracking-wide">{stat.label}</p>
          </motion.div>
        ))}
      </div>

      {/* Filters and Search */}
      <div className="rounded-2xl p-5" style={{ background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.07)' }}>
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          {/* Search */}
          <div className="relative flex-1 max-w-md">
            <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none">
              <MagnifyingGlassIcon className="h-4 w-4 text-slate-500" />
            </div>
            <input
              type="text"
              placeholder="Search clients..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="input-cyber w-full pl-9 text-sm"
            />
          </div>

          {/* Filters */}
          <div className="flex items-center gap-3">
            <select
              value={selectedType}
              onChange={(e) => setSelectedType(e.target.value)}
              className="input-cyber text-sm"
            >
              {CLIENT_TYPES.map((type) => (
                <option key={type.value} value={type.value}>{type.label}</option>
              ))}
            </select>

            <select
              value={selectedStatus}
              onChange={(e) => setSelectedStatus(e.target.value)}
              className="input-cyber text-sm"
            >
              {CLIENT_STATUS.map((status) => (
                <option key={status.value} value={status.value}>{status.label}</option>
              ))}
            </select>
          </div>
        </div>

        {/* Results count */}
        <div className="mt-3 text-xs text-slate-500">
          Showing <span className="text-slate-300 font-semibold">{filteredClients.length}</span> of <span className="text-slate-300 font-semibold">{Object.keys(clients).length}</span> clients
        </div>
      </div>

      {/* Clients Grid */}
      <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
        <AnimatePresence>
          {filteredClients.map(([clientId, client], index) => (
            <motion.div
              key={clientId}
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.95 }}
              transition={{ delay: index * 0.05 }}
            >
              <ClientCard
                clientId={clientId}
                client={client}
                onView={() => setSelectedClient({ id: clientId, ...client })}
                onDelete={() => handleDeleteClient({ id: clientId, ...client })}
              />
            </motion.div>
          ))}
        </AnimatePresence>
      </div>

      {/* Empty State */}
      {filteredClients.length === 0 && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          className="text-center py-12"
        >
          <UserPlusIcon className="mx-auto h-12 w-12 text-gray-400" />
          <h3 className="mt-2 text-sm font-medium text-gray-900 dark:text-white">No clients found</h3>
          <p className="mt-1 text-sm text-gray-500 dark:text-gray-400">
            {searchTerm || selectedType !== 'all' || selectedStatus !== 'all'
              ? 'Try adjusting your search or filters'
              : 'Get started by adding your first client'}
          </p>
          {!searchTerm && selectedType === 'all' && selectedStatus === 'all' && (
            <div className="mt-6">
              <button
                onClick={() => setIsAddModalOpen(true)}
                className="btn-primary"
              >
                <UserPlusIcon className="h-5 w-5 mr-2" />
                Add Client
              </button>
            </div>
          )}
        </motion.div>
      )}

      {/* Modals */}
      <AddClientModal
        isOpen={isAddModalOpen}
        onClose={() => setIsAddModalOpen(false)}
      />

      {selectedClient && (
        <ClientDetailsModal
          client={selectedClient}
          isOpen={!!selectedClient}
          onClose={() => setSelectedClient(null)}
        />
      )}

      <ConfirmDialog
        isOpen={!!clientToDelete}
        onClose={() => setClientToDelete(null)}
        onConfirm={confirmDelete}
        title="Delete Client"
        message={`Are you sure you want to delete client "${clientToDelete?.id}"? This action cannot be undone.`}
        confirmText="Delete"
        confirmButtonClass="btn-danger"
      />
    </div>
  )
}