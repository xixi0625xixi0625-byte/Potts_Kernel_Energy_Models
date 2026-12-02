#epistasis between position i and j on a background sequence x
#change x_i to a2 and x_j to b2
#epsilon = (E11 - E01) - (E10 - E00)
#potts: epsilon does not depend on the background
#def epistasis(energy, theta, background, i, j, a2, b2):
#    seqs = np.array([background, background, background, background])
#    seqs[1, i] = a2
#    seqs[2, j] = b2
#    seqs[3, i] = a2
#    seqs[3, j] = b2
#    E00, E10, E01, E11 = energy(seqs, theta)
#    return (E11 - E01) - (E10 - E00)

#epsilon
#over all data sequences as background
#and all changes at position i and j
#def epistasis_matrix(energy, theta):
#    strength = np.zeros((L, L))
#    for i, j in pairs:
#        values = []
#        for x in encoded_sequences:
#            for a2 in range(q):
#                for b2 in range(q):
#                    if a2 != x[i] and b2 != x[j]:
#                        values.append(abs(epistasis(energy, theta, x, i, j, a2, b2)))
#        strength[i, j] = np.mean(values)
#        strength[j, i] = strength[i, j]
#    return strength